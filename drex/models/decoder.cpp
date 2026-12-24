#include "drex/models/decoder.hpp"
#include "drex/common/setup_work.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/hal/backend.hpp"
#include "drex/planner/backend_select.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <string>

namespace drex {

namespace {

// Live GPU-prefill crossover: the placement's M* re-solved with the OnlineCalibrator's phase scales
// (a fixed strategy keeps its validated boundary instead).
std::size_t live_prefill_min_seq(const RuntimePlanner& planner, const hal::ModelPlacementPlan& pl, bool fixed) noexcept {
    if (fixed) return pl.prefill_gpu_min_seq;
    const auto* hp = static_cast<const hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
    return hp ? hp->adapted_prefill_min_seq(pl) : pl.prefill_gpu_min_seq;
}

// Tokens of a long prompt the CPU computes at once, so that they stay in its last-level cache: profiled (drex_probe stage 3) or from the
// size of that cache. The pieces are equal: every one of them reads all the weights, and a small rest would do so for a few tokens.
static std::size_t cpu_prompt_piece(const HardwareProfile& hw, std::size_t intermediate_size, std::size_t seq) {
    const std::size_t most = hw.attention.cpu_prefill_chunk > 0 ? std::max<std::size_t>(16, hw.attention.cpu_prefill_chunk)
                                                                : hw.analytic_prefill_chunk(std::max<std::size_t>(1, intermediate_size * 4));
    if (seq <= most) return seq;
    constexpr std::size_t kStrips = 24; // whole strips of the matrix kernels
    const std::size_t pieces = (seq + most - 1) / most, equal = (seq + pieces - 1) / pieces;
    return std::min(most, (equal + kStrips - 1) / kStrips * kStrips);
}

// Phase-Aware Hybrid only: feed the CPU chunked-prefill time back so the GPU crossover tracks
// background CPU load / throttling (tiny prompts are dominated by fixed overheads: skipped).
void record_cpu_prefill_phase(const RuntimePlanner& planner, const hal::ModelPlacementPlan& pl,
                              std::size_t seq, std::size_t past,
                              std::chrono::steady_clock::time_point t0) noexcept {
    if (pl.mode != hal::PlacementMode::GpuPrefillCpuDecode || seq < 16 || pl.prefill_s_cpu_us <= 0.0) return;
    auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
    if (!hp) return;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    hp->record_phase(hal::DeviceClass::CPU, us, hp->predict_prefill_us(pl, hal::DeviceClass::CPU, seq, past));
}


// Auto-detect text weight prefix ("model." vs "model.language_model.")
std::string detect_text_prefix(const SafetensorsArchive& arch) {
    if (arch.contains("model.language_model.embed_tokens.weight")) return "model.language_model.";
    if (arch.contains("language_model.model.embed_tokens.weight")) return "language_model.model.";
    return "model.";
}

// Auto-detect vision weight prefix ("visual." vs "model.visual.")
std::string detect_vision_prefix(const SafetensorsArchive& arch) {
    if (arch.contains("model.visual.patch_embed.proj.weight")) return "model.visual.";
    return "visual.";
}

Result<VisionEncoder> load_vision_encoder(const ModelConfig& cfg, SafetensorsArchive& arch) {
    const std::string vp = detect_vision_prefix(arch);
    if (!arch.contains(vp + "patch_embed.proj.weight")) {
        return VisionEncoder{}; // Text-only checkpoint
    }

    const auto& vc = cfg.vision;
    VisionWeights vw;
    auto pe = arch.get_bf16_2d_reshaped(vp + "patch_embed.proj.weight", vc.hidden_size, vc.patch_volume());
    if (!pe) return std::unexpected(pe.error());
    vw.patch_embed_w = *pe;

    vw.blocks.reserve(vc.depth);
    for (std::size_t i = 0; i < vc.depth; ++i) {
        const std::string bp = vp + "blocks." + std::to_string(i) + ".";
        VisionBlockWeights b;
        auto n1 = arch.get_bf16_1d(bp + "norm1.weight");
        auto n2 = arch.get_bf16_1d(bp + "norm2.weight");
        if (!n1) return std::unexpected(n1.error());
        if (!n2) return std::unexpected(n2.error());
        b.norm1 = RMSNorm(*n1, vc.rms_norm_eps);
        b.norm2 = RMSNorm(*n2, vc.rms_norm_eps);

        auto qkv = arch.get_bf16_2d(bp + "attn.qkv.weight");
        auto prj = arch.get_bf16_2d(bp + "attn.proj.weight");
        if (!qkv) return std::unexpected(qkv.error());
        if (!prj) return std::unexpected(prj.error());
        b.qkv_w  = *qkv;
        b.proj_w = *prj;
        if (arch.contains(bp + "attn.qkv.bias")) {
            auto qb = arch.get_f32_1d(bp + "attn.qkv.bias");
            if (!qb) return std::unexpected(qb.error());
            b.qkv_b = qb->data_handle();
        }
        if (arch.contains(bp + "attn.proj.bias")) {
            auto pb = arch.get_f32_1d(bp + "attn.proj.bias");
            if (!pb) return std::unexpected(pb.error());
            b.proj_b = pb->data_handle();
        }

        if (arch.contains(bp + "mlp.gate_proj.weight")) {
            b.use_swiglu = true;
            auto wg = arch.get_bf16_2d(bp + "mlp.gate_proj.weight");
            auto wu = arch.get_bf16_2d(bp + "mlp.up_proj.weight");
            auto wd = arch.get_bf16_2d(bp + "mlp.down_proj.weight");
            if (!wg) return std::unexpected(wg.error());
            if (!wu) return std::unexpected(wu.error());
            if (!wd) return std::unexpected(wd.error());
            b.swiglu = SwigluWeights{*wg, *wu, *wd};
        } else {
            b.use_swiglu = false;
            const std::string k1 = arch.contains(bp + "mlp.linear_fc1.weight") ? "mlp.linear_fc1" : "mlp.fc1";
            const std::string k2 = arch.contains(bp + "mlp.linear_fc2.weight") ? "mlp.linear_fc2" : "mlp.fc2";
            auto fc1 = arch.get_bf16_2d(bp + k1 + ".weight");
            auto fc2 = arch.get_bf16_2d(bp + k2 + ".weight");
            if (!fc1) return std::unexpected(fc1.error());
            if (!fc2) return std::unexpected(fc2.error());
            b.gelu.fc1_w = *fc1;
            b.gelu.fc2_w = *fc2;
            if (arch.contains(bp + k1 + ".bias")) {
                auto b1 = arch.get_f32_1d(bp + k1 + ".bias");
                if (!b1) return std::unexpected(b1.error());
                b.gelu.fc1_b = b1->data_handle();
            }
            if (arch.contains(bp + k2 + ".bias")) {
                auto b2 = arch.get_f32_1d(bp + k2 + ".bias");
                if (!b2) return std::unexpected(b2.error());
                b.gelu.fc2_b = b2->data_handle();
            }
        }
        vw.blocks.push_back(b);
    }

    auto mn = arch.get_bf16_1d(vp + "merger.ln_q.weight");
    auto m0 = arch.get_bf16_2d(vp + "merger.mlp.0.weight");
    auto m2 = arch.get_bf16_2d(vp + "merger.mlp.2.weight");
    if (!mn) return std::unexpected(mn.error());
    if (!m0) return std::unexpected(m0.error());
    if (!m2) return std::unexpected(m2.error());
    vw.merger_norm   = RMSNorm(*mn, vc.rms_norm_eps);
    vw.merger_mlp0_w = *m0;
    vw.merger_mlp2_w = *m2;
    if (arch.contains(vp + "merger.mlp.0.bias")) {
        auto mb0 = arch.get_f32_1d(vp + "merger.mlp.0.bias");
        if (!mb0) return std::unexpected(mb0.error());
        vw.merger_mlp0_b = mb0->data_handle();
    }
    if (arch.contains(vp + "merger.mlp.2.bias")) {
        auto mb2 = arch.get_f32_1d(vp + "merger.mlp.2.bias");
        if (!mb2) return std::unexpected(mb2.error());
        vw.merger_mlp2_b = mb2->data_handle();
    }

    return VisionEncoder(vc, std::move(vw));
}

template <typename LoadFn, typename ConvFn>
Result<MoeWeights> load_moe_weights(const ModelConfig& cfg, SafetensorsArchive& arch, const std::string& lp,
                                    LoadFn&& load_w, ConvFn&& conv_w) {
    MoeWeights mw;
    std::string gate_key = lp + "mlp.gate.weight";
    if (arch.contains(lp + "block_sparse_moe.gate.weight")) gate_key = lp + "block_sparse_moe.gate.weight";
    else if (arch.contains(lp + "feed_forward.router.weight")) gate_key = lp + "feed_forward.router.weight";

    auto rg = load_w(gate_key, WeightFormat::Empty, true);
    if (!rg) return std::unexpected(rg.error());
    mw.router_gate = *rg;
    mw.use_sigmoid_router = cfg.moe_use_sigmoid_router;
    mw.routed_scaling_factor = cfg.routed_scaling_factor;
    mw.n_group               = cfg.moe_n_group;
    mw.topk_group            = cfg.moe_topk_group;
    mw.group_score_top2      = cfg.moe_group_score_top2;

    if (arch.contains(lp + "mlp.gate.e_score_correction_bias")) {
        auto rb = arch.get_f32_1d(lp + "mlp.gate.e_score_correction_bias");
        if (rb) mw.routing_bias = rb->data_handle();
    }

    const std::size_t E = cfg.num_experts;
    mw.experts.reserve(E);

    const bool has_mlp_3d = arch.contains(lp + "mlp.experts.gate_up_proj") && arch.contains(lp + "mlp.experts.down_proj");
    const bool has_ff_3d  = arch.contains(lp + "feed_forward.experts.gate_up_proj") && arch.contains(lp + "feed_forward.experts.down_proj");
    if (has_mlp_3d || has_ff_3d) {
        const std::string p3 = has_mlp_3d ? (lp + "mlp.experts.") : (lp + "feed_forward.experts.");
        auto gu = arch.get_bf16_3d(p3 + "gate_up_proj");
        auto dn = arch.get_bf16_3d(p3 + "down_proj");
        if (!gu) return std::unexpected(gu.error());
        if (!dn) return std::unexpected(dn.error());
        if (E == 0 || gu->extent(0) < E || dn->extent(0) < E ||
            gu->extent(1) < 2 || (gu->extent(1) % 2) != 0 || gu->extent(2) == 0) {
            return fail(ErrorCode::InvalidDimension, "Invalid 3D MoE expert tensor shape in " + p3);
        }

        const std::size_t inter = gu->extent(1) / 2;
        const std::size_t H     = gu->extent(2);
        if (dn->extent(1) * dn->extent(2) != H * inter) {
            return fail(ErrorCode::InvalidDimension, "Mismatched 3D MoE down_proj dimensions in " + p3);
        }
        const std::size_t gu_stride = 2 * inter * H;
        const std::size_t dn_stride = H * inter;

        for (std::size_t e = 0; e < E; ++e) {
            const bf16* g_ptr = gu->data_handle() + e * gu_stride;
            const bf16* u_ptr = g_ptr + inter * H;
            const bf16* d_ptr = dn->data_handle() + e * dn_stride;
            mw.experts.push_back(SwigluWeights{
                conv_w(QuantLinearWeight(mdspan2d<const bf16>(g_ptr, inter, H))),
                conv_w(QuantLinearWeight(mdspan2d<const bf16>(u_ptr, inter, H))),
                conv_w(QuantLinearWeight(mdspan2d<const bf16>(d_ptr, H, inter))),
                cfg.use_geglu
            });
        }
    } else if (arch.contains(lp + "block_sparse_moe.experts.0.w1.weight")) {
        for (std::size_t e = 0; e < E; ++e) {
            const std::string ep = lp + "block_sparse_moe.experts." + std::to_string(e) + ".";
            auto wg = load_w(ep + "w1.weight", WeightFormat::Empty, true);
            auto wu = load_w(ep + "w3.weight", WeightFormat::Empty, true);
            auto wd = load_w(ep + "w2.weight", WeightFormat::Empty, true);
            if (!wg) return std::unexpected(wg.error());
            if (!wu) return std::unexpected(wu.error());
            if (!wd) return std::unexpected(wd.error());
            mw.experts.push_back(SwigluWeights{*wg, *wu, *wd, cfg.use_geglu});
        }
    } else {
        const std::string exp_base = arch.contains(lp + "feed_forward.experts.0.gate_proj.weight")
                                         ? (lp + "feed_forward.experts.")
                                         : (lp + "mlp.experts.");
        for (std::size_t e = 0; e < E; ++e) {
            const std::string ep = exp_base + std::to_string(e) + ".";
            auto wg = load_w(ep + "gate_proj.weight", WeightFormat::Empty, true);
            auto wu = load_w(ep + "up_proj.weight",   WeightFormat::Empty, true);
            auto wd = load_w(ep + "down_proj.weight", WeightFormat::Empty, true);
            if (!wg) return std::unexpected(wg.error());
            if (!wu) return std::unexpected(wu.error());
            if (!wd) return std::unexpected(wd.error());
            mw.experts.push_back(SwigluWeights{*wg, *wu, *wd, cfg.use_geglu});
        }
    }

    const std::string sh_prefix = arch.contains(lp + "mlp.shared_experts.gate_proj.weight")
                                      ? (lp + "mlp.shared_experts.")
                                      : (arch.contains(lp + "feed_forward.shared_expert.gate_proj.weight")
                                             ? (lp + "feed_forward.shared_expert.")
                                             : (lp + "mlp.shared_expert."));
    if (arch.contains(sh_prefix + "gate_proj.weight")) {
        mw.has_shared_expert = true;
        auto sg = load_w(sh_prefix + "gate_proj.weight", WeightFormat::Empty, true);
        auto su = load_w(sh_prefix + "up_proj.weight",   WeightFormat::Empty, true);
        auto sd = load_w(sh_prefix + "down_proj.weight", WeightFormat::Empty, true);
        if (!sg) return std::unexpected(sg.error());
        if (!su) return std::unexpected(su.error());
        if (!sd) return std::unexpected(sd.error());
        mw.shared_expert = SwigluWeights{*sg, *su, *sd, cfg.use_geglu};
        if (arch.contains(lp + "mlp.shared_expert_gate.weight")) {
            auto sgg = load_w(lp + "mlp.shared_expert_gate.weight", WeightFormat::Empty, true);
            if (!sgg) return std::unexpected(sgg.error());
            mw.shared_expert_gate = *sgg;
        }
    }

    return mw;
}

} // namespace

Result<std::unique_ptr<Qwen2Model>> Qwen2Model::create(
    const ModelConfig& cfg,
    SafetensorsArchive&& archive,
    std::size_t max_seq_len,
    WeightFormat runtime_quant,
    ThreadPool* quant_pool,
    bool pack_b,
    std::size_t max_batch_size)
{
    auto model = std::unique_ptr<Qwen2Model>(new Qwen2Model());
    model->cfg_ = cfg;
    model->archive_ = std::move(archive);

    auto conv_w = [&](const QuantLinearWeight& raw, WeightFormat fmt_override = WeightFormat::Empty,
                      bool allow_pack = true) -> QuantLinearWeight {
        WeightFormat target = (fmt_override != WeightFormat::Empty) ? fmt_override : runtime_quant;
        return convert_and_pack_weight(raw, target, allow_pack && pack_b, model->quant_arena_, quant_pool);
    };

    auto load_raw_w = [&](const std::string& key) -> Result<QuantLinearWeight> {
        if (model->archive_.contains(key)) {
            auto tv = model->archive_.get(key);
            if (tv && tv->dtype == DType::U8 && key.ends_with(".weight")) {
                std::string base = key.substr(0, key.size() - 7);
                if (model->archive_.contains(base + ".weight_scale")) {
                    auto stv = model->archive_.get(base + ".weight_scale");
                    if (stv && stv->dtype == DType::U8 && tv->shape.size() == 2) {
                        std::size_t rows = tv->shape[0];
                        std::size_t cols = tv->shape[1] * 2;
                        std::uint16_t gs = static_cast<std::uint16_t>(cfg.quant_group_size ? cfg.quant_group_size : 32);
                        return QuantLinearWeight::from_mxfp4(tv->ptr, stv->ptr, rows, cols, gs);
                    }
                }
            }
            return QuantLinearWeight::from_safetensors(model->archive_, key);
        }
        return fail(ErrorCode::InvalidArgument, "Safetensors raw weight not found: " + key);
    };

    auto load_w = [&](const std::string& key, WeightFormat fmt_override = WeightFormat::Empty,
                      bool allow_pack = true) -> Result<QuantLinearWeight> {
        if (model->archive_.contains(key)) {
            auto tv = model->archive_.get(key);
            if (tv && tv->dtype == DType::U8 && key.ends_with(".weight")) {
                std::string base = key.substr(0, key.size() - 7);
                if (model->archive_.contains(base + ".weight_scale")) {
                    auto stv = model->archive_.get(base + ".weight_scale");
                    if (stv && stv->dtype == DType::U8 && tv->shape.size() == 2) {
                        std::size_t rows = tv->shape[0];
                        std::size_t cols = tv->shape[1] * 2;
                        std::uint16_t gs = static_cast<std::uint16_t>(cfg.quant_group_size ? cfg.quant_group_size : 32);
                        return conv_w(QuantLinearWeight::from_mxfp4(tv->ptr, stv->ptr, rows, cols, gs),
                                      fmt_override, allow_pack);
                    }
                }
            }
            auto w = QuantLinearWeight::from_safetensors(model->archive_, key);
            if (!w) return std::unexpected(w.error());
            return conv_w(*w, fmt_override, allow_pack);
        }

        std::string base = key;
        if (base.ends_with(".weight")) base.resize(base.size() - 7);

        // MXFP4 blocks + scales
        if (model->archive_.contains(base + ".blocks") && model->archive_.contains(base + ".scales")) {
            auto bt = model->archive_.get(base + ".blocks");
            auto st = model->archive_.get(base + ".scales");
            if (!bt) return std::unexpected(bt.error());
            if (!st) return std::unexpected(st.error());
            if (bt->shape.size() >= 2) {
                std::size_t rows = bt->shape[0];
                std::size_t cols = (bt->numel() / rows) * 2;
                std::uint16_t gs = static_cast<std::uint16_t>(
                    (bt->shape.size() == 3) ? (bt->shape[2] * 2) : (cfg.quant_group_size ? cfg.quant_group_size : 32));
                return conv_w(QuantLinearWeight::from_mxfp4(bt->ptr, st->ptr, rows, cols, gs),
                              fmt_override, allow_pack);
            }
        }

        // AWQ / GPTQ qweight + scales (+ optional qzeros)
        if (model->archive_.contains(base + ".qweight") && model->archive_.contains(base + ".scales")) {
            auto qt = model->archive_.get(base + ".qweight");
            auto st = model->archive_.get(base + ".scales");
            if (!qt) return std::unexpected(qt.error());
            if (!st) return std::unexpected(st.error());
            if (qt->shape.size() != 2 || st->shape.size() != 2) {
                return fail(ErrorCode::InvalidDimension, "Expected 2D qweight/scales: " + key);
            }
            if (st->dtype != DType::F16 && st->dtype != DType::BF16) {
                return fail(ErrorCode::UnsupportedDtype, "Expected F16/BF16 scales for AWQ/GPTQ: " + key);
            }
            const bool is_awq = (cfg.quant_method == "awq") ||
                                (cfg.quant_method.empty() && qt->shape[1] * 8 == st->shape[1]);
            const std::size_t rows = st->shape[1];
            const std::size_t n_groups = st->shape[0];
            const std::size_t q_words = qt->shape[0];
            const bool col_major_gptq = (!is_awq && qt->shape[1] == rows && qt->shape[0] * 8 > rows);
            const bool col_major_awq  = (is_awq  && qt->shape[1] * 8 == rows);
            const std::size_t cols = col_major_gptq ? (q_words * 8) : (qt->shape[0]);
            if (rows == 0 || cols == 0 || (cols % 8) != 0 || (col_major_awq && (rows % 8) != 0)) {
                return fail(ErrorCode::InvalidDimension, "Invalid AWQ/GPTQ matrix shape: " + key);
            }
            const std::uint16_t gs = static_cast<std::uint16_t>(
                n_groups > 0 ? (cols / n_groups) : (cfg.quant_group_size ? cfg.quant_group_size : 128));
            const std::uint8_t s_dtype = (st->dtype == DType::BF16) ? 1u : 0u;

            // Transpose scales [n_groups, N] -> [N, n_groups]
            const std::size_t s_row_bytes = n_groups * 2;
            model->quant_arena_.emplace_back(rows * s_row_bytes);
            std::uint8_t* sc_rm = model->quant_arena_.back().data();
            for (std::size_t g = 0; g < n_groups; ++g) {
                for (std::size_t r = 0; r < rows; ++r) {
                    std::memcpy(sc_rm + (r * n_groups + g) * 2, st->ptr + (g * rows + r) * 2, 2);
                }
            }

            // Re-pack qweight into canonical row-major [N, K/8] uint32 words
            const std::size_t k_words = cols / 8;
            model->quant_arena_.emplace_back(rows * k_words * 4, 0);
            std::uint32_t* w_rm = reinterpret_cast<std::uint32_t*>(model->quant_arena_.back().data());
            const std::uint32_t* qraw = reinterpret_cast<const std::uint32_t*>(qt->ptr);
            static constexpr std::uint8_t kAwqOrder[8] = {0, 2, 4, 6, 1, 3, 5, 7};
            if (col_major_awq) {
                // AWQ disk shape [K, N/8] -> transpose to [N, K/8] preserving AWQ nibble lanes
                const std::size_t n_words = rows / 8;
                for (std::size_t r = 0; r < rows; ++r) {
                    const std::uint8_t sh = kAwqOrder[r & 7u] * 4u;
                    const std::size_t  nw = r >> 3;
                    for (std::size_t k = 0; k < cols; ++k) {
                        std::uint32_t nib = (qraw[k * n_words + nw] >> sh) & 0x0Fu;
                        w_rm[r * k_words + (k >> 3)] |= (nib << (kAwqOrder[k & 7u] * 4u));
                    }
                }
            } else if (col_major_gptq) {
                // GPTQ disk shape [K/8, N] -> transpose to [N, K/8]
                for (std::size_t k = 0; k < cols; ++k) {
                    const std::uint8_t sh = static_cast<std::uint8_t>((k & 7u) * 4u);
                    const std::size_t  kw = k >> 3;
                    for (std::size_t r = 0; r < rows; ++r) {
                        std::uint32_t nib = (qraw[kw * rows + r] >> sh) & 0x0Fu;
                        w_rm[r * k_words + kw] |= (nib << sh);
                    }
                }
            } else if (qt->shape[0] == rows && qt->shape[1] == k_words) {
                std::memcpy(w_rm, qraw, rows * k_words * 4);
            }

            // Optional qzeros [n_groups, N/8] -> transpose to [N, ceil(n_groups/8)]
            const std::uint32_t* z_rm = nullptr;
            if (model->archive_.contains(base + ".qzeros")) {
                if (auto zt = model->archive_.get(base + ".qzeros")) {
                    const std::size_t z_kw = (n_groups + 7) / 8;
                    const std::size_t z_nw = zt->shape.size() >= 2 ? zt->shape[1] : 0;
                    if (zt->shape.size() < 2 || zt->shape[0] < n_groups || z_nw < ((rows + 7) / 8)) {
                        return fail(ErrorCode::InvalidDimension, "Invalid AWQ/GPTQ qzeros shape: " + key);
                    }
                    model->quant_arena_.emplace_back(rows * z_kw * 4, 0);
                    std::uint32_t* zw = reinterpret_cast<std::uint32_t*>(model->quant_arena_.back().data());
                    const std::uint32_t* zraw = reinterpret_cast<const std::uint32_t*>(zt->ptr);
                    for (std::size_t r = 0; r < rows; ++r) {
                        const std::size_t nw = r >> 3;
                        const std::uint8_t rsh = is_awq ? (kAwqOrder[r & 7u] * 4u) : static_cast<std::uint8_t>((r & 7u) * 4u);
                        for (std::size_t g = 0; g < n_groups; ++g) {
                            std::uint32_t nib = (zraw[g * z_nw + nw] >> rsh) & 0x0Fu;
                            const std::uint8_t gsh = is_awq ? (kAwqOrder[g & 7u] * 4u) : static_cast<std::uint8_t>((g & 7u) * 4u);
                            zw[r * z_kw + (g >> 3)] |= (nib << gsh);
                        }
                    }
                    z_rm = zw;
                }
            }

            QuantLinearWeight qw = is_awq
                ? QuantLinearWeight::from_awq_int4(w_rm, sc_rm, z_rm, rows, cols, gs, s_dtype)
                : QuantLinearWeight::from_gptq_int4(w_rm, sc_rm, z_rm, rows, cols, gs, s_dtype);
            return conv_w(qw, fmt_override, allow_pack);
        }

        return fail(ErrorCode::InvalidArgument, "Safetensors weight not found: " + key);
    };

    const std::string tp = detect_text_prefix(model->archive_);
    const std::size_t eff_max_seq = std::min(max_seq_len, cfg.max_position_embeddings);
    const bool zc = cfg.rms_norm_zero_centered;

    if (cfg.vision.enabled) {
        auto vis = load_vision_encoder(cfg, model->archive_);
        if (!vis) return std::unexpected(vis.error());
        model->vision_ = std::move(*vis);
    }

    // Keep embeddings unwrapped (allow_pack = false) for O(1) row lookup; unwrap CPU-packed runtime formats
    WeightFormat emb_q = runtime_quant;
    if (emb_q == WeightFormat::BF16_VNNI2 || emb_q == WeightFormat::BF16_PACKED) emb_q = WeightFormat::BF16;
    if (emb_q == WeightFormat::F32_PACKED) emb_q = WeightFormat::F32;
    if (emb_q == WeightFormat::Q8_VNNI4 || emb_q == WeightFormat::Q4_VNNI4 ||
        emb_q == WeightFormat::GGUF_Q4_0) emb_q = WeightFormat::GGUF_Q8_0;
    auto emb = load_w(tp + "embed_tokens.weight", emb_q, false);
    if (!emb) return std::unexpected(emb.error());
    model->embedding_ = TokenEmbedding(*emb);

    auto fnorm = model->archive_.get_bf16_1d(tp + "norm.weight");
    if (!fnorm) return std::unexpected(fnorm.error());
    model->final_norm_ = RMSNorm(*fnorm, cfg.rms_norm_eps, zc);

    if (model->archive_.contains("lm_head.weight")) {
        auto lm = load_w("lm_head.weight", emb_q, true);
        if (!lm) return std::unexpected(lm.error());
        model->lm_head_ = LmHead(*lm);
    } else if (model->archive_.contains("language_model.lm_head.weight")) {
        auto lm = load_w("language_model.lm_head.weight", emb_q, true);
        if (!lm) return std::unexpected(lm.error());
        model->lm_head_ = LmHead(*lm);
    } else if (!pack_b) {
        model->lm_head_ = LmHead(*emb);
    } else {
        auto lm = load_w(tp + "embed_tokens.weight", emb_q, true);
        if (!lm) return std::unexpected(lm.error());
        model->lm_head_ = LmHead(*lm);
    }

    model->layers_.reserve(cfg.num_hidden_layers);
    std::size_t num_full_attn_layers = 0;
    std::size_t num_linear_attn_layers = 0;
    std::size_t num_mla_attn_layers = 0;

    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string lp = tp + "layers." + std::to_string(i) + ".";

        auto in_norm   = model->archive_.get_bf16_1d(lp + "input_layernorm.weight");
        auto post_norm = model->archive_.get_bf16_1d(lp + "post_attention_layernorm.weight");
        if (!in_norm)   return std::unexpected(in_norm.error());
        if (!post_norm) return std::unexpected(post_norm.error());

        QwenLayer layer;
        layer.input_norm     = RMSNorm(*in_norm, cfg.rms_norm_eps, zc);
        layer.post_attn_norm = RMSNorm(*post_norm, cfg.rms_norm_eps, zc);
        if (model->archive_.contains(lp + "pre_feedforward_layernorm.weight")) {
            auto pfn = model->archive_.get_bf16_1d(lp + "pre_feedforward_layernorm.weight");
            if (!pfn) return std::unexpected(pfn.error());
            layer.pre_ffn_norm = RMSNorm(*pfn, cfg.rms_norm_eps, zc);
        }
        if (model->archive_.contains(lp + "post_feedforward_layernorm.weight")) {
            auto pfn2 = model->archive_.get_bf16_1d(lp + "post_feedforward_layernorm.weight");
            if (!pfn2) return std::unexpected(pfn2.error());
            layer.post_ffn_norm = RMSNorm(*pfn2, cfg.rms_norm_eps, zc);
        }

        layer.attn_type = cfg.layer_type(i);
        if (model->archive_.contains(lp + "linear_attn.out_proj.weight")) {
            layer.attn_type = LayerAttnType::LinearAttention;
        } else if (cfg.is_mla() || model->archive_.contains(lp + "self_attn.kv_a_proj_with_mqa.weight")) {
            layer.attn_type = LayerAttnType::MlaAttention;
        }

        if (layer.attn_type == LayerAttnType::LinearAttention) {
            layer.dn_layer_idx = num_linear_attn_layers++;
            const std::string ap = lp + "linear_attn.";

            const std::size_t kdim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
            const std::size_t vdim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
            const std::size_t cdim = 2 * kdim + vdim;

            DeltaNetWeights dw;
            auto qkv = load_w(ap + "in_proj_qkv.weight");
            auto z   = load_w(ap + "in_proj_z.weight");
            auto a   = load_w(ap + "in_proj_a.weight");
            auto b   = load_w(ap + "in_proj_b.weight");
            auto c1d = model->archive_.get_bf16_2d_reshaped(ap + "conv1d.weight", cdim, cfg.linear_conv_kernel_dim);
            auto al  = model->archive_.get_f32_1d(ap + "A_log");
            auto dtb = model->archive_.get_f32_1d(ap + "dt_bias");
            auto nw  = model->archive_.get_bf16_1d(ap + "norm.weight");
            auto op  = load_w(ap + "out_proj.weight");
            if (!qkv) return std::unexpected(qkv.error());
            if (!z)   return std::unexpected(z.error());
            if (!a)   return std::unexpected(a.error());
            if (!b)   return std::unexpected(b.error());
            if (!c1d) return std::unexpected(c1d.error());
            if (!al)  return std::unexpected(al.error());
            if (!dtb) return std::unexpected(dtb.error());
            if (!nw)  return std::unexpected(nw.error());
            if (!op)  return std::unexpected(op.error());

            dw.in_proj_qkv = *qkv;
            dw.in_proj_z   = *z;
            dw.in_proj_a   = *a;
            dw.in_proj_b   = *b;
            dw.conv1d_w    = *c1d;
            dw.a_log       = *al;
            dw.dt_bias     = *dtb;
            dw.norm_w      = *nw;
            dw.out_proj    = *op;

            layer.linear_attn = GatedDeltaNet(
                cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                cfg.linear_conv_kernel_dim, cfg.rms_norm_eps, dw);
        } else if (layer.attn_type == LayerAttnType::MlaAttention) {
            layer.mla_layer_idx = num_mla_attn_layers++;
            const std::string ap = lp + "self_attn.";
            MlaWeights mw_attn;
            if (cfg.q_lora_rank > 0 && model->archive_.contains(ap + "q_a_proj.weight")) {
                auto qa = load_w(ap + "q_a_proj.weight");
                auto qb = load_w(ap + "q_b_proj.weight");
                if (!qa) return std::unexpected(qa.error());
                if (!qb) return std::unexpected(qb.error());
                mw_attn.q_a_proj = *qa;
                mw_attn.q_b_proj = *qb;
                if (model->archive_.contains(ap + "q_a_layernorm.weight")) {
                    auto qan = model->archive_.get_bf16_1d(ap + "q_a_layernorm.weight");
                    if (!qan) return std::unexpected(qan.error());
                    mw_attn.q_a_norm = RMSNorm(*qan, cfg.rms_norm_eps, false);
                }
            } else {
                auto qp = load_w(ap + "q_proj.weight");
                if (!qp) return std::unexpected(qp.error());
                mw_attn.q_proj = *qp;
            }
            auto kva = load_w(ap + "kv_a_proj_with_mqa.weight");
            auto kvan = model->archive_.get_bf16_1d(ap + "kv_a_layernorm.weight");
            auto kvb = load_w(ap + "kv_b_proj.weight");
            auto op  = load_w(ap + "o_proj.weight");
            if (!kva)  return std::unexpected(kva.error());
            if (!kvan) return std::unexpected(kvan.error());
            if (!kvb)  return std::unexpected(kvb.error());
            if (!op)   return std::unexpected(op.error());
            mw_attn.kv_a_proj_mqa = *kva;
            mw_attn.kv_a_norm     = RMSNorm(*kvan, cfg.rms_norm_eps, false);
            mw_attn.kv_b_proj     = *kvb;
            mw_attn.o_proj        = *op;

            layer.mla_attn = MlaAttention(
                cfg.num_attention_heads, cfg.q_lora_rank, cfg.kv_lora_rank,
                cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, mw_attn);
            layer.mla_attn.set_softmax_mscale(cfg.attn_softmax_mscale());
        } else {
            layer.kv_layer_idx = num_full_attn_layers++;
            GqaWeights gw;
            if (!model->archive_.contains(lp + "self_attn.q_proj.weight") &&
                model->archive_.contains(lp + "self_attn.qkv_proj.weight")) {
                auto raw_qkv = load_raw_w(lp + "self_attn.qkv_proj.weight");
                auto wo      = load_w(lp + "self_attn.o_proj.weight");
                if (!raw_qkv) return std::unexpected(raw_qkv.error());
                if (!wo)      return std::unexpected(wo.error());
                const std::size_t qdim  = cfg.num_attention_heads * cfg.head_dim;
                const std::size_t kvdim = cfg.num_key_value_heads * cfg.head_dim;
                gw.wq = conv_w(raw_qkv->slice_rows(0, qdim));
                gw.wk = conv_w(raw_qkv->slice_rows(qdim, kvdim));
                gw.wv = conv_w(raw_qkv->slice_rows(qdim + kvdim, kvdim));
                gw.wo = *wo;
            } else {
                auto wq = load_w(lp + "self_attn.q_proj.weight");
                auto wk = load_w(lp + "self_attn.k_proj.weight");
                auto wv = load_w(lp + "self_attn.v_proj.weight");
                auto wo = load_w(lp + "self_attn.o_proj.weight");
                if (!wq) return std::unexpected(wq.error());
                if (!wk) return std::unexpected(wk.error());
                if (!wv) return std::unexpected(wv.error());
                if (!wo) return std::unexpected(wo.error());
                gw.wq = *wq;
                gw.wk = *wk;
                gw.wv = *wv;
                gw.wo = *wo;
                gw.has_output_gate = cfg.attn_output_gate ||
                                     (wq->rows == 2 * cfg.num_attention_heads * cfg.head_dim);
            }

            if (model->archive_.contains(lp + "self_attn.q_proj.bias")) {
                auto bq = model->archive_.get_f32_1d(lp + "self_attn.q_proj.bias");
                if (!bq) return std::unexpected(bq.error());
                gw.bq = bq->data_handle();
            }
            if (model->archive_.contains(lp + "self_attn.k_proj.bias")) {
                auto bk = model->archive_.get_f32_1d(lp + "self_attn.k_proj.bias");
                if (!bk) return std::unexpected(bk.error());
                gw.bk = bk->data_handle();
            }
            if (model->archive_.contains(lp + "self_attn.v_proj.bias")) {
                auto bv = model->archive_.get_f32_1d(lp + "self_attn.v_proj.bias");
                if (!bv) return std::unexpected(bv.error());
                gw.bv = bv->data_handle();
            }
            if (model->archive_.contains(lp + "self_attn.q_norm.weight")) {
                auto qn = model->archive_.get_bf16_1d(lp + "self_attn.q_norm.weight");
                if (!qn) return std::unexpected(qn.error());
                gw.q_norm = RMSNorm(*qn, cfg.rms_norm_eps, zc);
            }
            if (model->archive_.contains(lp + "self_attn.k_norm.weight")) {
                auto kn = model->archive_.get_bf16_1d(lp + "self_attn.k_norm.weight");
                if (!kn) return std::unexpected(kn.error());
                gw.k_norm = RMSNorm(*kn, cfg.rms_norm_eps, zc);
            }
            gw.sliding_window = cfg.layer_sliding_window(i);
            gw.logit_softcap  = cfg.attn_logit_softcapping;
            if (cfg.query_pre_attn_scalar > 0.0f) {
                gw.scale_override = 1.0f / std::sqrt(cfg.query_pre_attn_scalar);
            }

            layer.full_attn = GqaAttention(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, gw);
        }

        const bool has_moe_layer = cfg.is_layer_moe(i) &&
                                   (model->archive_.contains(lp + "mlp.gate.weight") ||
                                    model->archive_.contains(lp + "block_sparse_moe.gate.weight") ||
                                    model->archive_.contains(lp + "feed_forward.router.weight"));
        if (has_moe_layer) {
            layer.is_moe = true;
            auto mw = load_moe_weights(cfg, model->archive_, lp, load_w, conv_w);
            if (!mw) return std::unexpected(mw.error());
            layer.moe_ffn = MoeFfn(cfg.num_experts_per_tok, cfg.norm_topk_prob, std::move(*mw));
        } else if (!model->archive_.contains(lp + "mlp.gate_proj.weight") &&
                   model->archive_.contains(lp + "mlp.gate_up_proj.weight")) {
            layer.is_moe = false;
            auto raw_gu = load_raw_w(lp + "mlp.gate_up_proj.weight");
            auto w_down = load_w(lp + "mlp.down_proj.weight");
            if (!raw_gu) return std::unexpected(raw_gu.error());
            if (!w_down) return std::unexpected(w_down.error());
            const std::size_t half_r = raw_gu->rows / 2;
            layer.dense_ffn = SwigluFfn(SwigluWeights{
                conv_w(raw_gu->slice_rows(0, half_r)),
                conv_w(raw_gu->slice_rows(half_r, half_r)),
                *w_down, cfg.use_geglu});
        } else {
            layer.is_moe = false;
            auto w_gate = load_w(lp + "mlp.gate_proj.weight");
            auto w_up   = load_w(lp + "mlp.up_proj.weight");
            auto w_down = load_w(lp + "mlp.down_proj.weight");
            if (!w_gate) return std::unexpected(w_gate.error());
            if (!w_up)   return std::unexpected(w_up.error());
            if (!w_down) return std::unexpected(w_down.error());
            layer.dense_ffn = SwigluFfn(SwigluWeights{*w_gate, *w_up, *w_down, cfg.use_geglu});
        }

        model->layers_.push_back(std::move(layer));
    }

    const std::size_t eff_batch = std::max<std::size_t>(1, max_batch_size);
    const std::size_t eff_rope_dim = cfg.is_mla() ? cfg.qk_rope_head_dim : cfg.rotary_dim();
    const RopeScalingConfig rsc = cfg.make_rope_scaling(eff_max_seq);
    model->rope_ = RotaryEmbedding(eff_max_seq, eff_rope_dim, cfg.rope_theta,
                                   cfg.has_mrope, cfg.mrope_section, rsc);
    if (cfg.rope_local_base_freq > 0.0f && cfg.sliding_window_pattern > 0 && !cfg.is_mla()) {
        RopeScalingConfig l_rsc;
        l_rsc.interleaved = cfg.rope_interleaved;
        model->rope_local_ = RotaryEmbedding(eff_max_seq, eff_rope_dim, cfg.rope_local_base_freq,
                                             false, {16, 24, 24}, l_rsc);
    }
    const bool defer_kv_numa = (quant_pool && quant_pool->numa_aware());
    model->kv_cache_ = KVCache(std::max<std::size_t>(1, num_full_attn_layers),
                               cfg.num_key_value_heads, eff_max_seq, cfg.head_dim, eff_batch, defer_kv_numa);
    if (defer_kv_numa) model->kv_cache_.numa_first_touch(*quant_pool);
    model->num_dn_layers_ = num_linear_attn_layers;
    model->num_mla_layers_ = num_mla_attn_layers;
    if (num_mla_attn_layers > 0) {
        model->mla_cache_ = MlaCache(num_mla_attn_layers, eff_max_seq, cfg.kv_lora_rank + cfg.qk_rope_head_dim, eff_batch);
    }

    if (num_linear_attn_layers > 0) {
        const std::size_t cdim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                 cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        model->dn_states_.resize(eff_batch * num_linear_attn_layers);
        for (auto& st : model->dn_states_) {
            st.init(cdim, cfg.linear_conv_kernel_dim,
                    cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        }
    }

    return model;
}

// ============================================================================
// Zero-Copy GGUF v2/v3 Model Loader (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16!)
// Supports both llama.cpp GGUF tensor names (`blk.{i}.*`) and HF names (`model.layers.{i}.*`)
// ============================================================================
Result<std::unique_ptr<Qwen2Model>> Qwen2Model::create_from_gguf(
    const ModelConfig& cfg,
    GgufArchive&& archive,
    std::size_t max_seq_len,
    bool pack_b,
    std::size_t max_batch_size,
    ThreadPool* quant_pool,
    WeightFormat runtime_quant)
{
    auto model = std::unique_ptr<Qwen2Model>(new Qwen2Model());
    model->cfg_ = cfg;
    model->archive_ = SafetensorsArchive{};
    model->gguf_archive_ = std::move(archive);

    auto& g = model->gguf_archive_;
    const std::size_t eff_max_seq = std::min(max_seq_len, cfg.max_position_embeddings);
    const bool zc = cfg.rms_norm_zero_centered;

    auto get_lin_raw = [&](const std::string& k1, const std::string& k2 = "") -> Result<QuantLinearWeight> {
        const std::string& k = g.contains(k1) ? k1 : k2;
        if (k.empty() || !g.contains(k)) {
            return fail(ErrorCode::InvalidArgument, "Missing GGUF weight tensor: " + k1);
        }
        auto tv = g.get(k);
        if (!tv) return std::unexpected(tv.error());
        return QuantLinearWeight::from_gguf(*tv);
    };

    auto conv_gguf_w = [&](const QuantLinearWeight& qw, bool allow_pack = true,
                           WeightFormat fmt_override = WeightFormat::Empty) -> QuantLinearWeight {
        WeightFormat target = (fmt_override != WeightFormat::Empty) ? fmt_override : runtime_quant;
        if (target != WeightFormat::Empty || (allow_pack && pack_b)) {
            return convert_and_pack_weight(
                qw, target != WeightFormat::Empty ? target : qw.format,
                allow_pack && pack_b, model->quant_arena_, quant_pool);
        }
        return qw;
    };

    auto get_lin = [&](const std::string& k1, const std::string& k2 = "", bool allow_pack = true,
                       WeightFormat fmt_override = WeightFormat::Empty) -> Result<QuantLinearWeight> {
        auto qw = get_lin_raw(k1, k2);
        if (!qw) return std::unexpected(qw.error());
        return conv_gguf_w(*qw, allow_pack, fmt_override);
    };

    auto get_norm = [&](const std::string& k1, const std::string& k2 = "") -> Result<RMSNorm> {
        const std::string& k = g.contains(k1) ? k1 : k2;
        if (k.empty() || !g.contains(k)) {
            return fail(ErrorCode::InvalidArgument, "Missing GGUF norm tensor: " + k1);
        }
        auto tv = g.get(k);
        if (!tv) return std::unexpected(tv.error());
        const std::size_t n = tv->numel();
        if (tv->type == GgmlType::BF16) {
            return RMSNorm(mdspan1d<const bf16>(reinterpret_cast<const bf16*>(tv->ptr), n), cfg.rms_norm_eps, zc);
        }
        aligned_vector<bf16> conv(n);
        if (tv->type == GgmlType::F32) {
            simd::f32_to_bf16_row(reinterpret_cast<const float*>(tv->ptr), conv.data(), n);
        } else if (tv->type == GgmlType::F16) {
            const std::uint16_t* sp = reinterpret_cast<const std::uint16_t*>(tv->ptr);
            for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(fp16_to_f32(sp[i]));
        } else {
            return fail(ErrorCode::UnsupportedDtype, "Unsupported GGUF 1D norm dtype: " + k);
        }
        const bf16* p = conv.data();
        model->aux_bf16_.push_back(std::move(conv));
        return RMSNorm(mdspan1d<const bf16>(p, n), cfg.rms_norm_eps, zc);
    };

    auto opt_bias = [&](const std::string& k1, const std::string& k2 = "") -> const float* {
        const std::string& k = g.contains(k1) ? k1 : k2;
        if (k.empty() || !g.contains(k)) return nullptr;
        auto tv = g.get(k);
        if (!tv) return nullptr;
        const std::size_t n = tv->numel();
        if (tv->type == GgmlType::F32) return reinterpret_cast<const float*>(tv->ptr);
        aligned_vector<float> conv(n);
        if (tv->type == GgmlType::BF16) {
            simd::bf16_to_f32_row(reinterpret_cast<const bf16*>(tv->ptr), conv.data(), n);
        } else if (tv->type == GgmlType::F16) {
            const std::uint16_t* sp = reinterpret_cast<const std::uint16_t*>(tv->ptr);
            for (std::size_t i = 0; i < n; ++i) conv[i] = fp16_to_f32(sp[i]);
        } else {
            return nullptr;
        }
        const float* p = conv.data();
        model->aux_f32_.push_back(std::move(conv));
        return p;
    };

    // 1. Token embeddings & LM head (zero-copy or converted per runtime_quant!)
    WeightFormat emb_q = runtime_quant;
    if (emb_q == WeightFormat::BF16_VNNI2 || emb_q == WeightFormat::BF16_PACKED) emb_q = WeightFormat::BF16;
    if (emb_q == WeightFormat::F32_PACKED) emb_q = WeightFormat::F32;
    if (emb_q == WeightFormat::Q8_VNNI4 || emb_q == WeightFormat::Q4_VNNI4 ||
        emb_q == WeightFormat::GGUF_Q4_0) emb_q = WeightFormat::GGUF_Q8_0;
    if (runtime_quant == WeightFormat::Empty) emb_q = WeightFormat::Empty;
    auto emb = get_lin("token_embd.weight", "model.embed_tokens.weight", false, emb_q);
    if (!emb) return std::unexpected(emb.error());
    model->embedding_ = TokenEmbedding(*emb);
    model->cfg_.vocab_size = emb->rows;

    auto fnorm = get_norm("output_norm.weight", "model.norm.weight");
    if (!fnorm) return std::unexpected(fnorm.error());
    model->final_norm_ = *fnorm;

    if (g.contains("output.weight") || g.contains("lm_head.weight")) {
        auto lm = get_lin("output.weight", "lm_head.weight");
        if (!lm) return std::unexpected(lm.error());
        model->lm_head_ = LmHead(*lm);
    } else if (runtime_quant == WeightFormat::Empty && !pack_b) {
        model->lm_head_ = LmHead(*emb);
    } else {
        auto lm = get_lin("token_embd.weight", "model.embed_tokens.weight", true);
        if (!lm) return std::unexpected(lm.error());
        model->lm_head_ = LmHead(*lm);
    }

    // 2. Decoder blocks
    model->layers_.reserve(cfg.num_hidden_layers);
    std::size_t num_full_attn_layers = 0;
    std::size_t num_mla_attn_layers  = 0;

    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string gp = "blk." + std::to_string(i) + ".";
        const std::string hp = "model.layers." + std::to_string(i) + ".";

        auto in_norm = get_norm(gp + "attn_norm.weight", hp + "input_layernorm.weight");
        if (!in_norm) return std::unexpected(in_norm.error());

        QwenLayer layer;
        layer.input_norm = *in_norm;

        if (g.contains(gp + "post_attention_norm.weight")) {
            auto pan = get_norm(gp + "post_attention_norm.weight", "");
            if (!pan) return std::unexpected(pan.error());
            layer.post_attn_norm = *pan;
            if (g.contains(gp + "ffn_norm.weight")) {
                auto pfn = get_norm(gp + "ffn_norm.weight", "");
                if (!pfn) return std::unexpected(pfn.error());
                layer.pre_ffn_norm = *pfn;
            }
            if (g.contains(gp + "post_ffw_norm.weight")) {
                auto pfn2 = get_norm(gp + "post_ffw_norm.weight", "");
                if (!pfn2) return std::unexpected(pfn2.error());
                layer.post_ffn_norm = *pfn2;
            }
        } else {
            auto post_norm = get_norm(gp + "ffn_norm.weight", hp + "post_attention_layernorm.weight");
            if (!post_norm) return std::unexpected(post_norm.error());
            layer.post_attn_norm = *post_norm;
        }

        const bool is_mla_blk = cfg.is_mla() || g.contains(gp + "attn_kv_a_mqa.weight");
        if (is_mla_blk) {
            layer.attn_type     = LayerAttnType::MlaAttention;
            layer.mla_layer_idx = num_mla_attn_layers++;
            MlaWeights mw_attn;
            if (g.contains(gp + "attn_q_a.weight")) {
                auto qa = get_lin(gp + "attn_q_a.weight", hp + "self_attn.q_a_proj.weight");
                auto qb = get_lin(gp + "attn_q_b.weight", hp + "self_attn.q_b_proj.weight");
                if (!qa) return std::unexpected(qa.error());
                if (!qb) return std::unexpected(qb.error());
                mw_attn.q_a_proj = *qa;
                mw_attn.q_b_proj = *qb;
                if (g.contains(gp + "attn_q_a_norm.weight")) {
                    auto qan = get_norm(gp + "attn_q_a_norm.weight", hp + "self_attn.q_a_layernorm.weight");
                    if (!qan) return std::unexpected(qan.error());
                    mw_attn.q_a_norm = *qan;
                }
            } else {
                auto qp = get_lin(gp + "attn_q.weight", hp + "self_attn.q_proj.weight");
                if (!qp) return std::unexpected(qp.error());
                mw_attn.q_proj = *qp;
            }
            auto kva  = get_lin(gp + "attn_kv_a_mqa.weight", hp + "self_attn.kv_a_proj_with_mqa.weight");
            auto kvan = get_norm(gp + "attn_kv_a_norm.weight", hp + "self_attn.kv_a_layernorm.weight");
            auto kvb  = get_lin(gp + "attn_kv_b.weight", hp + "self_attn.kv_b_proj.weight");
            auto op   = get_lin(gp + "attn_output.weight", hp + "self_attn.o_proj.weight");
            if (!kva)  return std::unexpected(kva.error());
            if (!kvan) return std::unexpected(kvan.error());
            if (!kvb)  return std::unexpected(kvb.error());
            if (!op)   return std::unexpected(op.error());
            mw_attn.kv_a_proj_mqa = *kva;
            mw_attn.kv_a_norm     = *kvan;
            mw_attn.kv_b_proj     = *kvb;
            mw_attn.o_proj        = *op;
            layer.mla_attn = MlaAttention(
                cfg.num_attention_heads, cfg.q_lora_rank, cfg.kv_lora_rank,
                cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, mw_attn);
            layer.mla_attn.set_softmax_mscale(cfg.attn_softmax_mscale());
        } else {
            layer.attn_type    = LayerAttnType::FullAttention;
            layer.kv_layer_idx = num_full_attn_layers++;
            GqaWeights gw;

            if (!g.contains(gp + "attn_q.weight") && g.contains(gp + "attn_qkv.weight")) {
                auto raw_qkv = get_lin_raw(gp + "attn_qkv.weight", hp + "self_attn.qkv_proj.weight");
                auto wo      = get_lin(gp + "attn_output.weight", hp + "self_attn.o_proj.weight");
                if (!raw_qkv) return std::unexpected(raw_qkv.error());
                if (!wo)      return std::unexpected(wo.error());
                const std::size_t qdim  = cfg.num_attention_heads * cfg.head_dim;
                const std::size_t kvdim = cfg.num_key_value_heads * cfg.head_dim;
                gw.wq = conv_gguf_w(raw_qkv->slice_rows(0, qdim));
                gw.wk = conv_gguf_w(raw_qkv->slice_rows(qdim, kvdim));
                gw.wv = conv_gguf_w(raw_qkv->slice_rows(qdim + kvdim, kvdim));
                gw.wo = *wo;
            } else {
                auto wq = get_lin(gp + "attn_q.weight",      hp + "self_attn.q_proj.weight");
                auto wk = get_lin(gp + "attn_k.weight",      hp + "self_attn.k_proj.weight");
                auto wv = get_lin(gp + "attn_v.weight",      hp + "self_attn.v_proj.weight");
                auto wo = get_lin(gp + "attn_output.weight", hp + "self_attn.o_proj.weight");
                if (!wq) return std::unexpected(wq.error());
                if (!wk) return std::unexpected(wk.error());
                if (!wv) return std::unexpected(wv.error());
                if (!wo) return std::unexpected(wo.error());
                gw.wq = *wq; gw.wk = *wk; gw.wv = *wv; gw.wo = *wo;
                gw.has_output_gate = cfg.attn_output_gate || (wq->rows == 2 * cfg.num_attention_heads * cfg.head_dim);
            }
            gw.bq = opt_bias(gp + "attn_q.bias", hp + "self_attn.q_proj.bias");
            gw.bk = opt_bias(gp + "attn_k.bias", hp + "self_attn.k_proj.bias");
            gw.bv = opt_bias(gp + "attn_v.bias", hp + "self_attn.v_proj.bias");

            if (g.contains(gp + "attn_q_norm.weight") || g.contains(hp + "self_attn.q_norm.weight")) {
                auto qn = get_norm(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight");
                if (!qn) return std::unexpected(qn.error());
                gw.q_norm = *qn;
            }
            if (g.contains(gp + "attn_k_norm.weight") || g.contains(hp + "self_attn.k_norm.weight")) {
                auto kn = get_norm(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight");
                if (!kn) return std::unexpected(kn.error());
                gw.k_norm = *kn;
            }
            gw.sliding_window = cfg.layer_sliding_window(i);
            gw.logit_softcap  = cfg.attn_logit_softcapping;
            if (cfg.query_pre_attn_scalar > 0.0f) {
                gw.scale_override = 1.0f / std::sqrt(cfg.query_pre_attn_scalar);
            }
            layer.full_attn = GqaAttention(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, gw);
        }

        if (cfg.is_layer_moe(i) && g.contains(gp + "ffn_gate_inp.weight") &&
            g.contains(gp + "ffn_gate_exps.weight") && g.contains(gp + "ffn_up_exps.weight") &&
            g.contains(gp + "ffn_down_exps.weight")) {
            layer.is_moe = true;
            MoeWeights mw;
            auto rg = get_lin(gp + "ffn_gate_inp.weight");
            if (!rg) return std::unexpected(rg.error());
            mw.router_gate = *rg;
            mw.use_sigmoid_router    = cfg.moe_use_sigmoid_router;
            mw.routed_scaling_factor = cfg.routed_scaling_factor;
            mw.n_group               = cfg.moe_n_group;
            mw.topk_group            = cfg.moe_topk_group;
            mw.group_score_top2      = cfg.moe_group_score_top2;
            mw.routing_bias          = opt_bias(gp + "ffn_exp_probs_bias.bias");

            auto load_exps_raw = [&](const std::string& name) -> Result<QuantLinearWeight> {
                auto tv = g.get(name);
                if (!tv) return std::unexpected(tv.error());
                auto qw = QuantLinearWeight::from_gguf(*tv);
                if (!qw) return std::unexpected(qw.error());
                if (tv->shape.size() == 3) {
                    // GgufArchive reverses ggml ne[] into row-major order: [n_expert, rows_per_expert, cols]
                    qw->rows = tv->shape[0] * tv->shape[1];
                    qw->cols = tv->shape[2];
                }
                return qw;
            };
            auto raw_ge = load_exps_raw(gp + "ffn_gate_exps.weight");
            auto raw_ue = load_exps_raw(gp + "ffn_up_exps.weight");
            auto raw_de = load_exps_raw(gp + "ffn_down_exps.weight");
            if (!raw_ge) return std::unexpected(raw_ge.error());
            if (!raw_ue) return std::unexpected(raw_ue.error());
            if (!raw_de) return std::unexpected(raw_de.error());

            const std::size_t E = std::max<std::size_t>(1, cfg.num_experts);
            if (raw_ge->rows < E || (raw_ge->rows % E) != 0 || raw_ue->rows != raw_ge->rows || (raw_de->rows % E) != 0) {
                return fail(ErrorCode::InvalidDimension, "Invalid GGUF stacked MoE expert rows in " + gp);
            }
            const std::size_t exp_inter = raw_ge->rows / E;
            const std::size_t exp_H     = raw_de->rows / E;
            if (exp_inter == 0 || exp_H == 0) {
                return fail(ErrorCode::InvalidDimension, "Zero-sized GGUF MoE expert slice in " + gp);
            }
            mw.experts.reserve(E);
            for (std::size_t e = 0; e < E; ++e) {
                mw.experts.push_back(SwigluWeights{
                    conv_gguf_w(raw_ge->slice_rows(e * exp_inter, exp_inter)),
                    conv_gguf_w(raw_ue->slice_rows(e * exp_inter, exp_inter)),
                    conv_gguf_w(raw_de->slice_rows(e * exp_H, exp_H)),
                    cfg.use_geglu
                });
            }
            if (g.contains(gp + "ffn_gate_shexp.weight") &&
                g.contains(gp + "ffn_up_shexp.weight") &&
                g.contains(gp + "ffn_down_shexp.weight")) {
                mw.has_shared_expert = true;
                auto sg = get_lin(gp + "ffn_gate_shexp.weight");
                auto su = get_lin(gp + "ffn_up_shexp.weight");
                auto sd = get_lin(gp + "ffn_down_shexp.weight");
                if (!sg) return std::unexpected(sg.error());
                if (!su) return std::unexpected(su.error());
                if (!sd) return std::unexpected(sd.error());
                mw.shared_expert = SwigluWeights{*sg, *su, *sd, cfg.use_geglu};
                // Qwen2-MoE sigmoid shared-expert gate: llama.cpp stores it as a 1-D [n_embd] tensor
                if (g.contains(gp + "ffn_gate_inp_shexp.weight")) {
                    auto tv = g.get(gp + "ffn_gate_inp_shexp.weight");
                    if (tv && tv->type == GgmlType::F32 && tv->numel() == cfg.hidden_size) {
                        QuantLinearWeight sgw;
                        sgw.ptr    = tv->ptr;
                        sgw.rows   = 1;
                        sgw.cols   = cfg.hidden_size;
                        sgw.format = WeightFormat::F32;
                        mw.shared_expert_gate = sgw;
                    } else if (tv && tv->shape.size() >= 2) {
                        auto sgq = QuantLinearWeight::from_gguf(*tv);
                        if (sgq) {
                            sgq->rows = 1;
                            sgq->cols = cfg.hidden_size;
                            mw.shared_expert_gate = *sgq;
                        }
                    }
                }
            }
            layer.moe_ffn = MoeFfn(cfg.num_experts_per_tok, cfg.norm_topk_prob, std::move(mw));
        } else if (!g.contains(gp + "ffn_gate.weight") && !g.contains(hp + "mlp.gate_proj.weight") &&
                   g.contains(gp + "ffn_up.weight")) {
            layer.is_moe = false;
            auto raw_up = get_lin_raw(gp + "ffn_up.weight");
            auto wd     = get_lin(gp + "ffn_down.weight", hp + "mlp.down_proj.weight");
            if (!raw_up) return std::unexpected(raw_up.error());
            if (!wd)     return std::unexpected(wd.error());
            const std::size_t half_r = raw_up->rows / 2;
            layer.dense_ffn = SwigluFfn(SwigluWeights{
                conv_gguf_w(raw_up->slice_rows(0, half_r)),
                conv_gguf_w(raw_up->slice_rows(half_r, half_r)),
                *wd, cfg.use_geglu});
        } else {
            layer.is_moe = false;
            auto wg = get_lin(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight");
            auto wu = get_lin(gp + "ffn_up.weight",   hp + "mlp.up_proj.weight");
            auto wd = get_lin(gp + "ffn_down.weight", hp + "mlp.down_proj.weight");
            if (!wg) return std::unexpected(wg.error());
            if (!wu) return std::unexpected(wu.error());
            if (!wd) return std::unexpected(wd.error());
            layer.dense_ffn = SwigluFfn(SwigluWeights{*wg, *wu, *wd, cfg.use_geglu});
        }

        model->layers_.push_back(std::move(layer));
    }

    auto get_gguf_f32_vec = [&](const std::string& k) -> std::vector<float> {
        std::vector<float> v;
        if (!g.contains(k)) return v;
        auto tv = g.get(k);
        if (!tv) return v;
        const std::size_t n = tv->numel();
        if (tv->type == GgmlType::F32) {
            const auto* fp = reinterpret_cast<const float*>(tv->ptr);
            v.assign(fp, fp + n);
        } else if (tv->type == GgmlType::F16) {
            const auto* sp = reinterpret_cast<const std::uint16_t*>(tv->ptr);
            v.resize(n);
            for (std::size_t i = 0; i < n; ++i) v[i] = fp16_to_f32(sp[i]);
        } else if (tv->type == GgmlType::BF16) {
            v.resize(n);
            simd::bf16_to_f32_row(reinterpret_cast<const bf16*>(tv->ptr), v.data(), n);
        }
        return v;
    };

    const std::size_t eff_batch = std::max<std::size_t>(1, max_batch_size);
    const std::size_t eff_rope_dim = cfg.is_mla() ? cfg.qk_rope_head_dim : cfg.rotary_dim();
    {
        // GGUF stores RoPE frequency factors as tensors: rope_freqs (Llama 3) or rope_factors_{short,long} (Phi-3/4).
        ModelConfig& mcfg = model->cfg_;
        if (g.contains("rope_freqs.weight")) {
            mcfg.rope_short_factors = get_gguf_f32_vec("rope_freqs.weight");
            mcfg.rope_long_factors.clear();
        } else {
            if (g.contains("rope_factors_short.weight")) mcfg.rope_short_factors = get_gguf_f32_vec("rope_factors_short.weight");
            if (g.contains("rope_factors_long.weight"))  mcfg.rope_long_factors  = get_gguf_f32_vec("rope_factors_long.weight");
        }
    }
    const RopeScalingConfig rsc = model->cfg_.make_rope_scaling(eff_max_seq);
    model->rope_ = RotaryEmbedding(eff_max_seq, eff_rope_dim, cfg.rope_theta,
                                   cfg.has_mrope, cfg.mrope_section, rsc);
    if (cfg.rope_local_base_freq > 0.0f && cfg.sliding_window_pattern > 0 && !cfg.is_mla()) {
        RopeScalingConfig l_rsc;
        l_rsc.interleaved = cfg.rope_interleaved;
        model->rope_local_ = RotaryEmbedding(eff_max_seq, eff_rope_dim, cfg.rope_local_base_freq,
                                             false, {16, 24, 24}, l_rsc);
    }
    const bool defer_kv_numa = (quant_pool && quant_pool->numa_aware());
    model->kv_cache_ = KVCache(std::max<std::size_t>(1, num_full_attn_layers),
                               cfg.num_key_value_heads, eff_max_seq, cfg.head_dim,
                               eff_batch, defer_kv_numa);
    if (defer_kv_numa) model->kv_cache_.numa_first_touch(*quant_pool);
    model->num_mla_layers_ = num_mla_attn_layers;
    if (num_mla_attn_layers > 0) {
        model->mla_cache_ = MlaCache(num_mla_attn_layers, eff_max_seq, cfg.kv_lora_rank + cfg.qk_rope_head_dim, eff_batch);
    }
    return model;
}

void Qwen2Model::ensure_hidden_scratch(std::size_t seq_len) {
    const std::size_t need = seq_len * cfg_.hidden_size;
    if (hidden_.size()    < need) hidden_.resize(need);
    if (norm_buf_.size()  < need) norm_buf_.resize(need);
    if (delta_buf_.size() < need) delta_buf_.resize(need);
}

void Qwen2Model::ensure_batch_capacity(std::size_t batch_size) {
    kv_cache_.ensure_batch_size(batch_size);
    mla_cache_.ensure_batch_capacity(batch_size);
    if (resident_) (void)resident_->ensure_batch_capacity(batch_size);
    if (num_dn_layers_ > 0 && dn_states_.size() < batch_size * num_dn_layers_) {
        const std::size_t old_slots = dn_states_.size();
        const std::size_t new_slots = batch_size * num_dn_layers_;
        dn_states_.resize(new_slots);
        const std::size_t cdim = 2 * cfg_.linear_num_key_heads * cfg_.linear_key_head_dim +
                                 cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
        for (std::size_t s = old_slots; s < new_slots; ++s) {
            dn_states_[s].init(cdim, cfg_.linear_conv_kernel_dim,
                               cfg_.linear_num_value_heads, cfg_.linear_key_head_dim, cfg_.linear_value_head_dim);
        }
    }
}

void Qwen2Model::maybe_scale_embeddings(std::size_t num_tokens) noexcept {
    if (!cfg_.scale_embeddings_sqrt_d || num_tokens == 0) return;
    const float sc = std::sqrt(static_cast<float>(cfg_.hidden_size));
    const std::size_t n = num_tokens * cfg_.hidden_size;
    for (std::size_t i = 0; i < n; ++i) {
        hidden_[i] = bf16::from_float(hidden_[i].to_float() * sc);
    }
}

void Qwen2Model::apply_final_softcap(std::span<float> logits) const noexcept {
    const float cap = cfg_.final_logit_softcapping;
    if (cap <= 0.0f) return;
    const float inv_cap = 1.0f / cap;
    for (float& v : logits) {
        v = cap * std::tanh(v * inv_cap);
    }
}

void Qwen2Model::record_recent_token(std::size_t slot, std::size_t tok) {
    if (recent_tokens_.size() <= slot) recent_tokens_.resize(slot + 1);
    if (recent_gen_start_.size() <= slot) recent_gen_start_.resize(slot + 1, 0);
    auto& v = recent_tokens_[slot];
    v.push_back(tok);
    constexpr std::size_t kWindow = 512;
    if (v.size() > kWindow) {
        const std::size_t drop = v.size() - kWindow;
        v.erase(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(drop));
        auto& g = recent_gen_start_[slot];
        g = (g > drop) ? (g - drop) : 0;
    }
}

void Qwen2Model::mark_prompt_end(std::size_t slot) {
    if (recent_gen_start_.size() <= slot) recent_gen_start_.resize(slot + 1, 0);
    recent_gen_start_[slot] = (slot < recent_tokens_.size()) ? recent_tokens_[slot].size() : 0;
}

std::span<const std::size_t> Qwen2Model::generated_recent(std::size_t slot) const noexcept {
    if (slot >= recent_tokens_.size()) return {};
    const auto& v = recent_tokens_[slot];
    const std::size_t g = (slot < recent_gen_start_.size()) ? std::min(recent_gen_start_[slot], v.size()) : 0;
    return std::span<const std::size_t>(v.data() + g, v.size() - g);
}

void Qwen2Model::make_cpu_planner(const RuntimePlanner& planner) {
    cpu_decode_planner_ = std::make_unique<RuntimePlanner>(planner);
    cpu_decode_planner_->clear_accelerator_hooks();
}

strategy::StrategyPlan Qwen2Model::resolve_plan(const RuntimePlanner& planner) {
    if (strategy_) return *strategy_;
    strategy::StrategyPlan p;
    auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
    if (!hp || !planner.hetero_fn()) return p;
    if (ensure_resident_ready(planner) && resident_key_) {
        p.backend        = hal::backend_kind_name(resident_key_->kind);
        p.device_index   = resident_key_->index;
        p.gpu_layers     = placement_.gpu_layers;
        p.lm_head_on_gpu = placement_.lm_head_on_gpu;
        switch (placement_.mode) {
            case hal::PlacementMode::GpuPrefillCpuDecode:
                p.placement           = strategy::Placement::GpuPrefillCpuDecode;
                p.gpu_prefill_min_seq = std::max<std::size_t>(1, placement_.prefill_gpu_min_seq);
                break;
            case hal::PlacementMode::GpuResidentFull: p.placement = strategy::Placement::GpuResident; break;
            default: p.placement = strategy::Placement::Tiered; break;
        }
        return p;
    }
    if (!hp->gpu_allowed() && !hp->npu_allowed()) return p;
    const auto& caps = hp->gpu_allowed() ? hp->gpu_profile().caps : hp->npu_profile().caps;
    p.placement    = strategy::Placement::PerOperator;
    p.backend      = hal::backend_kind_name(caps.backend);
    p.device_index = caps.device_index;
    return p;
}

const RuntimePlanner& Qwen2Model::route(const RuntimePlanner& planner) {
    if (!strategy_ || strategy_->placement != strategy::Placement::CpuOnly || !planner.hetero_fn()) return planner;
    if (!cpu_decode_planner_) make_cpu_planner(planner);
    return *cpu_decode_planner_;
}

void Qwen2Model::set_strategy(const strategy::StrategyPlan* plan) {
    reset();
    if (plan) strategy_ = *plan;
    else      strategy_.reset();
    // resident_ stays cached: activate_resident() reuses it when it fits the new plan
    cpu_decode_planner_.reset();
    resident_attempted_ = false;
    resident_active_    = false;
    gpu_paged_kv_ready_ = false;
    placement_ = hal::ModelPlacementPlan{};
    fallback_reason_.clear();
    executed_ = strategy::Placement::CpuOnly;
}

strategy::ModelWorkload Qwen2Model::describe_workload() const {
    strategy::ModelWorkload w;
    w.architecture       = cfg_.model_type;
    w.kv_dtype           = kv_dtype_name(kv_cache_.dtype());
    w.layers             = layers_.size();
    w.hidden             = cfg_.hidden_size;
    w.heads              = cfg_.num_attention_heads;
    w.kv_heads           = cfg_.num_key_value_heads;
    w.head_dim           = cfg_.head_dim;
    w.vocab              = cfg_.vocab_size;
    w.max_seq_len        = kv_cache_.max_seq_len();
    const std::size_t kv_elem = kv_cache_.dtype() == KvCacheDtype::BF16 ? sizeof(bf16) : 1u;
    w.kv_bytes_per_token = 2 * layers_.size() * cfg_.num_key_value_heads * cfg_.head_dim * kv_elem;
    w.tied_embeddings    = cfg_.tie_word_embeddings;
    w.multimodal         = vision_.valid();
    w.bos_token_id       = cfg_.bos_token_id;
    w.add_bos_token      = cfg_.add_bos_token;

    w.attention_windows.resize(layers_.size());
    // One entry per kernel call, with the same (N, K, stride) the kernel gives to the planner
    const auto linear = [&](const char* role, const QuantLinearWeight& m) {
        w.add({role, m.format, m.rows, m.cols, m.row_bytes(), 0, 1, false});
    };
    for (const auto& lay : layers_) {
        if (lay.attn_type != LayerAttnType::FullAttention || lay.is_moe) continue;
        const auto& g = lay.full_attn.weights();
        const auto& f = lay.dense_ffn.weights();
        w.sliding_window = std::max(w.sliding_window, g.sliding_window);
        w.attention_windows[static_cast<std::size_t>(&lay - layers_.data())] = g.sliding_window;
        w.add({"qkv", g.wq.format, g.wq.rows + g.wk.rows + g.wv.rows, g.wq.cols,
               (g.wq.row_bytes() + g.wk.row_bytes() + g.wv.row_bytes()) / 3, 0, 1, false});
        linear("attn_out", g.wo);
        w.add({"ffn_gate_up", f.w_gate.format, f.w_gate.rows, f.w_gate.cols, f.w_gate.row_bytes(),
               f.w_gate.row_bytes() + f.w_up.row_bytes(), 1, false});
        linear("ffn_down", f.w_down);
    }
    const auto& lm = lm_head_.weight();
    w.add({"lm_head", lm.format, lm.rows, lm.cols, lm.row_bytes(), 0, 1, true});
    return w;
}

void Qwen2Model::for_each_weight(const std::function<void(const QuantLinearWeight&, std::size_t, WeightUse)>& fn) const {
    const auto use = [&](std::size_t l, std::initializer_list<const QuantLinearWeight*> ws) { for (const auto* w : ws) fn(*w, l, WeightUse::Multiply); };
    const auto ffn = [&](std::size_t l, const SwigluWeights& f) { use(l, {&f.w_gate, &f.w_up, &f.w_down}); };
    fn(embedding_.weight(), 0, WeightUse::Lookup);
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const auto& lay = layers_[l];
        if (lay.attn_type == LayerAttnType::FullAttention) {
            const auto& g = lay.full_attn.weights();
            use(l, {&g.wq, &g.wk, &g.wv, &g.wo});
        } else if (lay.attn_type == LayerAttnType::MlaAttention) {
            const auto& m = lay.mla_attn.weights();
            use(l, {&m.q_proj, &m.q_a_proj, &m.q_b_proj, &m.kv_a_proj_mqa, &m.kv_b_proj, &m.o_proj});
        } else {
            const auto& d = lay.linear_attn.weights();
            use(l, {&d.in_proj_qkv, &d.in_proj_z, &d.in_proj_a, &d.in_proj_b, &d.out_proj});
        }
        if (lay.is_moe) {
            const auto& m = lay.moe_ffn.weights();
            for (const auto& e : m.experts) ffn(l, e);
            if (m.has_shared_expert) ffn(l, m.shared_expert);
        } else {
            ffn(l, lay.dense_ffn.weights());
        }
    }
    use(layers_.size(), {&lm_head_.weight()});
}

double Qwen2Model::time_operator(const strategy::OperatorShape& op, std::size_t first, std::size_t instances,
                                 const RuntimePlanner& planner, ThreadPool& pool, std::size_t batch) {
    struct Call { int kind; std::size_t layer; }; // 0 qkv, 1 attn_out, 2 gate+up, 3 down, 4 lm_head
    std::vector<Call> calls;
    const auto is = [&](const QuantLinearWeight& m, std::size_t n, bool last) {
        return m.format == op.fmt && n == op.N && m.cols == op.K && last == op.last_token_only;
    };
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const auto& lay = layers_[l];
        if (lay.attn_type != LayerAttnType::FullAttention || lay.is_moe) continue;
        const auto& g = lay.full_attn.weights();
        const auto& f = lay.dense_ffn.weights();
        const bool fused_stride = op.stream_row_bytes > op.row_bytes;
        if (!fused_stride && is(g.wq, g.wq.rows + g.wk.rows + g.wv.rows, false)) calls.push_back({0, l});
        if (!fused_stride && is(g.wo, g.wo.rows, false))                         calls.push_back({1, l});
        if (fused_stride && is(f.w_gate, f.w_gate.rows, false))                  calls.push_back({2, l});
        if (!fused_stride && is(f.w_down, f.w_down.rows, false))                 calls.push_back({3, l});
    }
    if (is(lm_head_.weight(), lm_head_.weight().rows, true)) calls.push_back({4, 0});
    if (calls.empty() || instances == 0 || batch == 0) return 0.0;

    aligned_vector<bf16> x(batch * op.K), y(batch * std::max<std::size_t>(op.N, 1));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = bf16::from_float(0.01f * static_cast<float>(static_cast<int>(i % 17) - 8));
    const mdspan2d<const bf16> in(x.data(), batch, op.K);
    // How many rows a screened head leaves depends on the input: take turns on the hidden states of the last tokens
    if (calls.back().kind == 4 && hidden_seen_ > 0 && hidden_ring_.size() == kHiddenRing * op.K)
        std::copy_n(hidden_ring_.data() + first % std::min(hidden_seen_, kHiddenRing) * op.K, op.K, x.data());
    std::size_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < std::min(instances, calls.size()); ++i) {
        const Call c = calls[(first + i) % calls.size()];
        if (c.kind == 4) { sink += lm_head_.forward_argmax(std::span<const bf16>(x.data(), op.K), planner, pool); continue; }
        const auto& g = layers_[c.layer].full_attn.weights();
        const auto& f = layers_[c.layer].dense_ffn.weights();
        const mdspan2d<bf16> out(y.data(), batch, op.N);
        switch (c.kind) {
            case 0:
                ops::fused_qkv_quant_bf16_out(
                    mdspan2d<bf16>(y.data(), batch, g.wq.rows), mdspan2d<bf16>(y.data() + batch * g.wq.rows, batch, g.wk.rows),
                    mdspan2d<bf16>(y.data() + batch * (g.wq.rows + g.wk.rows), batch, g.wv.rows), in,
                    g.wq, g.bq, g.wk, g.bk, g.wv, g.bv, planner, pool);
                break;
            case 1: ops::linear_quant_bf16_out(out, in, g.wo, nullptr, planner, pool); break;
            case 2: ops::fused_gate_up_swiglu_quant_bf16(out, in, f.w_gate, f.w_up, planner, pool, f.use_geglu); break;
            default: ops::linear_quant_bf16_out(out, in, f.w_down, nullptr, planner, pool); break;
        }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    static volatile std::size_t keep = 0;
    keep = sink;
    return s;
}

Status Qwen2Model::check_kv() const {
    if (kv_lost_) return fail(ErrorCode::DeviceLost, "Accelerator failed and its KV cache could not be recovered; reset the sequence");
    return {};
}

bool Qwen2Model::ensure_resident_ready(const RuntimePlanner& planner) {
    if (resident_attempted_) return resident_active_;
    resident_attempted_ = true;
    resident_active_    = activate_resident(planner);
    const bool no_resident = strategy_ && (strategy_->placement == strategy::Placement::CpuOnly ||
                                           strategy_->placement == strategy::Placement::PerOperator);
    if (!resident_active_ && !no_resident) {
        resident_.reset();
        resident_key_.reset();
        if (strategy_ && fallback_reason_.empty()) fallback_reason_ = "accelerator plan could not be set up";
    }
    return resident_active_;
}

bool Qwen2Model::activate_resident(const RuntimePlanner& planner) {
    if (strategy_ && strategy_->placement == strategy::Placement::CpuOnly) return false;
    if (!planner.hetero_fn() || !planner.hetero_planner_ptr() || layers_.empty()) return false;
    auto* hp  = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
    const bool npu_plan = strategy_ && strategy_->placement == strategy::Placement::NpuResident;
    if ((hp->allowed_mask() & (npu_plan ? hal::kMaskNPU : hal::kMaskGPU)) == 0) {
        fallback_reason_ = "device excluded by the hardware mask";
        return false;
    }
    hal::IComputeBackend* gpu = nullptr;
    if (strategy_) {
        const hal::BackendKind kind = hal::parse_backend_kind(strategy_->backend);
        gpu = hal::BackendRegistry::instance().get(kind, strategy_->device_index);
        if (!gpu) { fallback_reason_ = "backend " + strategy_->backend + " is not available"; return false; }
        if (!npu_plan) hp->pin_gpu(kind, strategy_->device_index);
        if (strategy_->placement == strategy::Placement::PerOperator) return false;
    } else {
        // Workload-specific GPU API for THIS model (weight format + head_dim): the probe's
        // per-dtype winner or the measured end-to-end score. Chosen once per model so the
        // resident engine never alternates between two APIs on the same GPU.
        WeightFormat model_fmt = WeightFormat::BF16;
        for (const auto& lay : layers_) {
            if (lay.attn_type == LayerAttnType::FullAttention && !lay.is_moe) {
                model_fmt = lay.full_attn.weights().wq.format;
                break;
            }
        }
        auto& reg = hal::BackendRegistry::instance();
        auto registered = [](const hal::AcceleratorProfile& ap, void* vreg) -> bool {
            return static_cast<hal::BackendRegistry*>(vreg)->get(ap.caps.backend) != nullptr;
        };
        (void)hp->select_gpu_for_workload(model_fmt, cfg_.head_dim, registered, &reg);
        gpu = hal::selected_backend(*hp, hal::DeviceClass::GPU);
    }
    if (!gpu || !gpu->is_available()) return false;

    auto gpus = hal::same_api_gpus(*gpu);
    if (gpus.empty()) gpus.push_back(gpu);
    const hal::BackendKind gpu_kind = gpu->kind();
    const bool can_try_tp = (gpus.size() >= 2 && gpu_kind == hal::BackendKind::CUDA &&
                             (cfg_.num_attention_heads % gpus.size()) == 0 &&
                             (cfg_.num_key_value_heads % gpus.size()) == 0 &&
                             (cfg_.intermediate_size % gpus.size()) == 0);

    auto gpu_supports_wt = [gpu_kind](const QuantLinearWeight& W) noexcept {
        return W.ptr && W.rows > 0 && W.cols > 0 && W.row_scales == nullptr &&
               (hal::resident_format_supported(gpu_kind, W.format, W.cols) || hal::resident_format_decoded(gpu_kind, W.format, W.cols));
    };
    const auto device_bytes = [gpu_kind](const QuantLinearWeight& W) noexcept {
        return W.rows * (hal::resident_format_decoded(gpu_kind, W.format, W.cols) ? W.cols * sizeof(std::uint16_t) : W.row_bytes());
    };

    hal::ModelMemoryFootprint fp;
    fp.hidden_size       = cfg_.hidden_size;
    fp.intermediate_size = cfg_.intermediate_size;
    fp.vocab_size        = cfg_.vocab_size;
    fp.max_seq_len       = kv_cache_.max_seq_len();
    fp.head_dim          = cfg_.head_dim;
    fp.num_heads         = cfg_.num_attention_heads;
    const std::size_t kv_elem_bytes = (kv_cache_.dtype() == KvCacheDtype::BF16) ? sizeof(bf16) : 1u;
    fp.kv_bytes_per_layer =
        2ull * kv_cache_.batch_size() * cfg_.num_key_value_heads * kv_cache_.max_seq_len() * cfg_.head_dim * kv_elem_bytes;
    fp.activation_workspace_bytes = 64ull * 1024ull * 1024ull;

    fp.layer_weight_bytes.reserve(layers_.size());
    for (const auto& lay : layers_) {
        if (lay.attn_type != LayerAttnType::FullAttention || lay.is_moe) {
            break;
        }
        const auto& gw = lay.full_attn.weights();
        const auto& fw = lay.dense_ffn.weights();
        if (fp.layer_weight_bytes.empty()) {
            fp.primary_weight_fmt = gw.wq.format;
        }
        if (!gpu_supports_wt(gw.wq) || !gpu_supports_wt(gw.wk) || !gpu_supports_wt(gw.wv) || !gpu_supports_wt(gw.wo) ||
            !gpu_supports_wt(fw.w_gate) || !gpu_supports_wt(fw.w_up) || !gpu_supports_wt(fw.w_down)) {
            break;
        }
        fp.layer_weight_bytes.push_back(device_bytes(gw.wq) + device_bytes(gw.wk) + device_bytes(gw.wv) + device_bytes(gw.wo) +
                                        device_bytes(fw.w_gate) + device_bytes(fw.w_up) + device_bytes(fw.w_down));
    }
    const std::size_t prefix_len = fp.layer_weight_bytes.size();
    const bool full_model_resident = (prefix_len == layers_.size());
    if (prefix_len == 0) {
        return false;
    }

    const auto& lmw = lm_head_.weight();
    fp.lm_head_gpu_supported = full_model_resident && gpu_supports_wt(lmw);
    fp.lm_head_bytes = full_model_resident ? device_bytes(lmw) : 0ull;
    fp.all_layers_gpu_supported = true;

    std::size_t avail_vram = gpu->free_memory_bytes();
    const bool allow_tp_now = can_try_tp && full_model_resident;
    if (allow_tp_now) {
        std::size_t sum_vram = 0;
        for (auto* g : gpus) {
            if (g && g->is_available()) sum_vram += g->free_memory_bytes();
        }
        if (sum_vram > avail_vram) avail_vram = sum_vram;
    }

    placement_ = hp->plan_model_placement(fp, avail_vram);
    if (strategy_) {
        // The plan decides; the solver's cost terms are kept only for predicted-vs-actual telemetry
        const auto& s = *strategy_;
        const std::size_t L = layers_.size();
        if (s.placement != strategy::Placement::Tiered && !full_model_resident) {
            fallback_reason_ = "not every layer can run on " + s.backend;
            return false;
        }
        placement_.num_layers     = L;
        placement_.gpu_backend    = gpu_kind;
        placement_.npu_layers     = 0;
        placement_.lm_head_on_gpu = s.lm_head_on_gpu && fp.lm_head_gpu_supported;
        placement_.gpu_layers     = s.placement == strategy::Placement::Tiered ? std::min({s.gpu_layers, prefix_len, L}) : L;
        placement_.cpu_layers     = L - placement_.gpu_layers;
        if (s.placement == strategy::Placement::GpuPrefillCpuDecode) {
            placement_.mode                = hal::PlacementMode::GpuPrefillCpuDecode;
            placement_.prefill_gpu_min_seq = std::max<std::size_t>(1, s.gpu_prefill_min_seq);
            placement_.lm_head_on_gpu      = false;
            placement_.cpu_layers          = L;
        } else {
            placement_.mode = placement_.lm_head_on_gpu && placement_.gpu_layers == L
                ? hal::PlacementMode::GpuResidentFull : hal::PlacementMode::TieredGpuNpuCpu;
            if (placement_.mode != hal::PlacementMode::GpuResidentFull) placement_.lm_head_on_gpu = false;
        }
    }
    if (placement_.gpu_layers == 0) return false;
    if (!full_model_resident) {
        placement_.mode          = hal::PlacementMode::TieredGpuNpuCpu;
        placement_.lm_head_on_gpu = false;
        placement_.num_layers    = layers_.size();
        placement_.cpu_layers    = layers_.size() - placement_.gpu_layers;
    }

    auto build_desc = [&](std::size_t n_layers, bool lm_head_flag) {
        hal::ResidentModelDesc desc;
        desc.kernel_search = kernel_search;
        desc.hidden_size       = cfg_.hidden_size;
        desc.intermediate_size = cfg_.intermediate_size;
        desc.vocab_size        = cfg_.vocab_size;
        desc.num_heads         = cfg_.num_attention_heads;
        desc.num_kv_heads      = cfg_.num_key_value_heads;
        desc.head_dim          = cfg_.head_dim;
        desc.rotary_dim        = rope_.rotary_dim();
        desc.max_seq_len       = rope_.max_seq_len();
        desc.max_batch_size    = kv_cache_.batch_size();
        desc.kv_dtype          = kv_cache_.dtype();
        desc.rope_interleaved  = rope_.interleaved();
        desc.cos_table         = rope_.cos_ptr();
        desc.sin_table         = rope_.sin_ptr();
        desc.cos_table_local   = rope_local_ ? rope_local_->cos_ptr() : nullptr;
        desc.sin_table_local   = rope_local_ ? rope_local_->sin_ptr() : nullptr;

        desc.layers.reserve(n_layers);
        for (std::size_t i = 0; i < n_layers; ++i) {
            const auto& lay = layers_[i];
            const auto& gw  = lay.full_attn.weights();
            const auto& fw  = lay.dense_ffn.weights();
            hal::ResidentLayerDesc ld;
            ld.in_norm_w          = lay.input_norm.weight_ptr();
            ld.post_norm_w        = lay.post_attn_norm.weight_ptr();
            ld.norm_eps           = lay.input_norm.eps();
            ld.norm_zero_centered = lay.input_norm.zero_centered();
            ld.wq = gw.wq; ld.wk = gw.wk; ld.wv = gw.wv; ld.wo = gw.wo;
            ld.bq = gw.bq; ld.bk = gw.bk; ld.bv = gw.bv;
            ld.q_norm_w = gw.q_norm.valid() ? gw.q_norm.weight_ptr() : nullptr;
            ld.k_norm_w = gw.k_norm.valid() ? gw.k_norm.weight_ptr() : nullptr;
            ld.w_gate   = fw.w_gate;
            ld.w_up     = fw.w_up;
            ld.w_down   = fw.w_down;
            ld.has_output_gate     = gw.has_output_gate;
            ld.use_geglu           = fw.use_geglu;
            ld.sliding_window      = gw.sliding_window;
            ld.attn_logit_softcap  = gw.logit_softcap;
            ld.attn_scale_override = gw.scale_override;
            ld.pre_ffn_norm_w      = lay.pre_ffn_norm.valid() ? lay.pre_ffn_norm.weight_ptr() : nullptr;
            ld.post_ffn_norm_w     = lay.post_ffn_norm.valid() ? lay.post_ffn_norm.weight_ptr() : nullptr;
            desc.layers.push_back(ld);
        }

        desc.has_lm_head              = lm_head_flag;
        desc.embed_tied_with_lm_head  = lm_head_flag && embedding_.weight().valid() &&
                                        embedding_.weight().ptr == lmw.ptr &&
                                        embedding_.weight().format == lmw.format &&
                                        embedding_.weight().rows == lmw.rows &&
                                        embedding_.weight().cols == lmw.cols;
        desc.embed_scale              = cfg_.scale_embeddings_sqrt_d
                                            ? std::sqrt(static_cast<float>(cfg_.hidden_size))
                                            : 1.0f;
        desc.final_norm_w             = final_norm_.weight_ptr();
        desc.final_norm_eps           = final_norm_.eps();
        desc.final_norm_zero_centered = final_norm_.zero_centered();
        desc.final_logit_softcap      = cfg_.final_logit_softcapping;
        desc.lm_head_w                = lmw;
        return desc;
    };

    const ResidentKey key{gpu_kind, gpu->caps().device_index, placement_.gpu_layers, placement_.lm_head_on_gpu};
    if (resident_ && (!resident_key_ || !resident_key_->serves(key))) {
        resident_.reset(); // free its device memory before building the next one
        resident_key_.reset();
    }
    auto desc = build_desc(placement_.gpu_layers, placement_.lm_head_on_gpu);
    if (allow_tp_now && !resident_) {
        auto tp_res = hal::create_multi_gpu_resident_transformer(gpus, desc);
        if (tp_res && (placement_.mode != hal::PlacementMode::GpuPrefillCpuDecode || (*tp_res)->supports_kv_sync())) {
            resident_ = std::move(*tp_res);
        } else if (!strategy_) {
            placement_ = hp->plan_model_placement(fp, gpu->free_memory_bytes());
            if (placement_.gpu_layers == 0) return false;
            desc = build_desc(placement_.gpu_layers, placement_.lm_head_on_gpu);
        }
    }
    if (!resident_) {
        device_weights_.clear();
        const auto decode = [&](QuantLinearWeight& w) {
            if (!w.ptr || !hal::resident_format_decoded(gpu_kind, w.format, w.cols)) return;
            auto& f16 = device_weights_.emplace_back(w.rows * w.cols);
            std::vector<float> row(w.cols);
            for (std::size_t n = 0; n < w.rows; ++n) {
                ops::dequantize_row_to_f32(w, n, row.data());
                for (std::size_t k = 0; k < w.cols; ++k) f16[n * w.cols + k] = f32_to_fp16(row[k]);
            }
            w = QuantLinearWeight(WeightFormat::F16, reinterpret_cast<const std::uint8_t*>(f16.data()), w.rows, w.cols);
        };
        for (auto& l : desc.layers)
            for (auto* w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down}) decode(*w);
        if (desc.has_lm_head) decode(desc.lm_head_w);
        auto res = gpu->create_resident_transformer(desc);
        if (gpu_kind == hal::BackendKind::Vulkan) device_weights_.clear(); // it made copies; OpenCL may read them in place
        if (!res || (placement_.mode == hal::PlacementMode::GpuPrefillCpuDecode && !(*res)->supports_kv_sync())) {
            fallback_reason_ = res ? "backend cannot export its KV cache" : res.error().message;
            placement_ = hal::ModelPlacementPlan{};
            return false;
        }
        resident_ = std::move(*res);
    }
    setup_counters().uploads.fetch_add(1, std::memory_order_relaxed);
    if (!resident_key_) resident_key_ = key;
    if (placement_.mode == hal::PlacementMode::GpuPrefillCpuDecode) {
        // Keep the measured CPU kernels and VNNI cache. Per-op accelerator hooks
        // would split decode again and upload extra copies of resident weights.
        // A shared-decode strategy measured the opposite and keeps the hooks.
        if (strategy_ && strategy_->shared_decode) return true;
        make_cpu_planner(planner);

        // Count logical projections once, including the vocabulary projection.
        cpu_decode_rows_ = lmw.rows;
        cpu_decode_ops_ = 1;
        for (const auto& layer : desc.layers) {
            for (const auto* w : {&layer.wq, &layer.wk, &layer.wv, &layer.wo,
                                  &layer.w_gate, &layer.w_up, &layer.w_down}) {
                cpu_decode_rows_ += w->rows;
                ++cpu_decode_ops_;
            }
        }
    }
    return true;
}

void Qwen2Model::sync_gpu_kv_to_cpu(std::size_t batch_idx) {
    if (resident_ && gpu_kv_len_ > cpu_kv_len_ && kv_cache_.dtype() == KvCacheDtype::BF16) {
        if (resident_->export_kv_to_host(kv_cache_, cpu_kv_len_, gpu_kv_len_ - cpu_kv_len_, batch_idx)) {
            cpu_kv_len_ = gpu_kv_len_;
        }
    }
}

std::string Qwen2Model::placement_summary(const RuntimePlanner* planner) const {
    if (strategy_ && strategy_->placement == strategy::Placement::CpuOnly) return "CPU-Only (strategy)";
    if (!resident_ || !resident_active_) {
        if (planner && planner->hetero_planner_ptr() && planner->hetero_fn()) {
            auto* hp = static_cast<const hal::HeterogeneousPlanner*>(planner->hetero_planner_ptr());
            std::uint8_t m = hp->allowed_mask();
            if (m == hal::kMaskCPU) return "CPU-Only (" + std::string(isa_name(planner->hw().best_isa)) + ")";
            return "Per-Op Heterogeneous [" + hal::hw_mask_name(m) + "]";
        }
        return "CPU-Only";
    }
    std::string s;
    if (placement_.mode == hal::PlacementMode::GpuResidentFull) {
        s = "GPU-Resident Full (" + std::to_string(placement_.gpu_layers) + "/"
          + std::to_string(layers_.size()) + " layers + LM Head";
        if (resident_->graph_enabled()) s += ", CUDA Graph";
        s += ")";
    } else if (placement_.mode == hal::PlacementMode::GpuPrefillCpuDecode) {
        s = "Phase-Aware Hybrid (" + std::string(hal::backend_kind_name(placement_.gpu_backend))
          + " Prefill M>=" + std::to_string(placement_.prefill_gpu_min_seq) + " + CPU Decode)";
    } else {
        s = "Tiered (GPU " + std::to_string(placement_.gpu_layers)
          + " -> NPU " + std::to_string(placement_.npu_layers)
          + " -> CPU " + std::to_string(placement_.cpu_layers) + " layers)";
    }
    return s;
}

void Qwen2Model::run_layers(std::size_t seq_len, const RuntimePlanner& planner, ThreadPool& pool,
                            std::span<const std::array<std::size_t, 3>> pos3d, bool single_token_bits) {
    run_layers_batch(std::span<const std::size_t>(&seq_len, 1), planner, pool, pos3d, single_token_bits);
}

namespace {
// Rows of the shortest sequence, or 0 when one of them is a single token (a decode step)
std::size_t shortest_prompt(std::span<const std::size_t> seq_lens) noexcept {
    std::size_t n = seq_lens.empty() ? 0 : seq_lens[0];
    for (const std::size_t s : seq_lens) n = std::min(n, s);
    return n > 1 ? n : 0;
}
} // namespace

void Qwen2Model::run_layers_batch(std::span<const std::size_t> seq_lens, const RuntimePlanner& planner,
                                  ThreadPool& pool, std::span<const std::array<std::size_t, 3>> pos3d, bool single_token_bits) {
    const std::size_t B = seq_lens.size();
    std::size_t total_seq = 0;
    for (std::size_t s : seq_lens) total_seq += s;

    if (layers_.empty()) {
        for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(seq_lens[b], b);
        return;
    }

    std::size_t start_layer = 0;
    if (pos3d.empty() && !cpu_kv_only_seq_ && ensure_resident_ready(planner) &&
        placement_.mode != hal::PlacementMode::GpuPrefillCpuDecode &&
        resident_ && resident_->num_resident_layers() > 0 &&
        resident_->ensure_batch_capacity(B)) {
        std::vector<std::size_t> past_lens(B);
        for (std::size_t b = 0; b < B; ++b) past_lens[b] = kv_cache_.seq_len(b);
        std::uint64_t ops = 0, rows = 0;
        if (resident_->forward_layers(hidden_.data(), hidden_.data(), seq_lens, past_lens, ops, rows)) {
            if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr())) {
                hp->record_resident_forward(ops, rows);
            }
            start_layer = resident_->num_resident_layers();
            executed_ = start_layer >= layers_.size() ? strategy::Placement::GpuResident : strategy::Placement::Tiered;
            if (start_layer >= layers_.size()) {
                for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(seq_lens[b], b);
                return;
            }
        } else {
            // The CPU can take over only if it holds the past: either there is none, or it is exported
            bool recovered = true;
            for (std::size_t b = 0; b < B; ++b)
                recovered = recovered && (past_lens[b] == 0 ||
                    (resident_->supports_kv_sync() && resident_->num_resident_layers() == layers_.size() &&
                     resident_->export_kv_to_host(kv_cache_, 0, past_lens[b], b)));
            fallback_reason_ = "accelerator forward failed, continued on the CPU";
            cpu_kv_only_seq_ = true;
            if (!recovered) { kv_lost_ = true; return; }
        }
    }

    const std::size_t H = cfg_.hidden_size;
    mdspan2d<bf16>       hidden(hidden_.data(), total_seq, H);
    mdspan2d<const bf16> hidden_c(hidden_.data(), total_seq, H);
    mdspan2d<bf16>       normed(norm_buf_.data(), total_seq, H);
    mdspan2d<const bf16> normed_c(norm_buf_.data(), total_seq, H);
    mdspan2d<bf16>       delta(delta_buf_.data(), total_seq, H);
    mdspan2d<const bf16> delta_c(delta_buf_.data(), total_seq, H);

    // Reuse scratch pointer array for DeltaNet batch states
    static thread_local std::vector<DeltaNetState*> dn_ptrs;
    if (num_dn_layers_ > 0 && dn_ptrs.size() < B) dn_ptrs.resize(B);

    const tile::PromptScope prompts(single_token_bits ? 0 : shortest_prompt(seq_lens));
    // First active CPU/NPU layer input norm (subsequent layers fuse input_norm with prior layer residual add!)
    layers_[start_layer].input_norm.forward(hidden_c, normed, planner, pool);

    for (std::size_t l = start_layer; l < layers_.size(); ++l) {
        const auto& layer = layers_[l];

        // 1. Attention: Full GQA, Gated DeltaNet, or DeepSeek MLA
        if (layer.attn_type == LayerAttnType::LinearAttention) {
            if (B == 1) {
                layer.linear_attn.forward(normed_c, delta, dn_states_[layer.dn_layer_idx], planner, pool);
            } else {
                for (std::size_t b = 0; b < B; ++b) {
                    dn_ptrs[b] = &dn_states_[b * num_dn_layers_ + layer.dn_layer_idx];
                }
                layer.linear_attn.forward_batch(normed_c, delta, std::span<DeltaNetState*>(dn_ptrs.data(), B),
                                                seq_lens, planner, pool);
            }
        } else if (layer.attn_type == LayerAttnType::MlaAttention) {
            if (B == 1) {
                layer.mla_attn.forward(normed_c, delta, layer.mla_layer_idx, mla_cache_, rope_, planner, pool);
            } else {
                layer.mla_attn.forward_batch(normed_c, delta, layer.mla_layer_idx, mla_cache_, rope_, planner, pool, seq_lens);
            }
        } else {
            const RotaryEmbedding& layer_rope =
                (rope_local_.has_value() && layer.full_attn.weights().sliding_window > 0) ? *rope_local_ : rope_;
            if (B == 1) {
                layer.full_attn.forward(normed_c, delta, layer.kv_layer_idx, kv_cache_, layer_rope,
                                        gqa_scratch_, planner, pool, pos3d);
            } else {
                layer.full_attn.forward_batch(normed_c, delta, layer.kv_layer_idx, kv_cache_, layer_rope,
                                              gqa_scratch_, planner, pool, seq_lens, pos3d);
            }
        }

        // 2. Post-Attn Norm + Residual Add (+ optional Gemma 2/3 Pre-FFN Norm)
        if (layer.pre_ffn_norm.valid()) {
            layer.post_attn_norm.forward(delta_c, delta, planner, pool);
            layer.pre_ffn_norm.forward_fused_residual(hidden, delta_c, normed, planner, pool);
        } else {
            layer.post_attn_norm.forward_fused_residual(hidden, delta_c, normed, planner, pool);
        }

        // 3. MLP: Sparse MoE OR Dense SwiGLU/GeGLU
        if (layer.is_moe) {
            layer.moe_ffn.forward(normed_c, delta, ffn_scratch_, planner, pool);
        } else {
            layer.dense_ffn.forward(normed_c, delta, ffn_scratch_, planner, pool);
        }
        if (layer.post_ffn_norm.valid()) {
            layer.post_ffn_norm.forward(delta_c, delta, planner, pool);
        }

        // 4. Inter-Layer Fused Residual Add + Next Layer Input RMSNorm (saves L-1 passes & barriers!)
        if (l + 1 < layers_.size()) {
            layers_[l + 1].input_norm.forward_fused_residual(hidden, delta_c, normed, planner, pool);
        } else {
            ops::residual_add_bf16(hidden, delta_c, planner, pool);
        }
    }

    for (std::size_t b = 0; b < B; ++b) {
        kv_cache_.advance(seq_lens[b], b);
        if (num_mla_layers_ > 0) mla_cache_.advance(seq_lens[b], b);
    }
}

std::size_t Qwen2Model::pick_token(const SamplingParams& sampling, const RuntimePlanner& planner, ThreadPool& pool) {
    const std::size_t H = cfg_.hidden_size, V = cfg_.vocab_size;
    const std::span<const bf16> hidden(norm_buf_.data(), H);
    const bool greedy = sampling.is_plain_greedy(), softcap = cfg_.final_logit_softcapping > 0.0f;
    if (hidden_ring_.size() != kHiddenRing * H) hidden_ring_.resize(kHiddenRing * H);
    std::copy_n(hidden.data(), H, hidden_ring_.data() + hidden_seen_++ % kHiddenRing * H);
    if (!(greedy ? track_confidence_ : softcap))
        return lm_head_.sample(hidden, sampling, rng_, logits_scratch_, planner, pool, recent_tokens_[0], generated_recent(0));
    if (logits_scratch_.size() < V) logits_scratch_.resize(V);
    const std::span<float> logits(logits_scratch_.data(), V);
    lm_head_.forward_logits(hidden, logits, planner, pool);
    apply_final_softcap(logits);
    const std::size_t tok = lm_head_.sample_from_logits(logits, sampling, rng_, recent_tokens_[0], generated_recent(0));
    if (track_confidence_) {
        float sum = 0.0f; // of exp(logit - best)
        for (const float x : logits) sum += std::exp(x - logits[tok]);
        confidence_ = 1.0f / sum;
    }
    return tok;
}

Result<std::size_t> Qwen2Model::prefill(
    std::span<const std::size_t> tokens,
    const SamplingParams& sampling,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    if (tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty prompt tokens");
    if (kv_cache_.seq_len() + tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Prompt exceeds KV cache capacity");
    }
    const RuntimePlanner& planner = route(planner_in);
    executed_ = strategy::Placement::CpuOnly;

    const std::size_t seq = tokens.size();
    const std::size_t H   = cfg_.hidden_size;
    ensure_hidden_scratch(seq);
    if (recent_tokens_.empty()) recent_tokens_.resize(1);
    recent_tokens_[0].clear();
    for (std::size_t t : tokens) record_recent_token(0, t);
    mark_prompt_end(0);

    const bool res_ready = !cpu_kv_only_seq_ && ensure_resident_ready(planner);
    if (res_ready && placement_.mode == hal::PlacementMode::GpuResidentFull &&
        sampling.is_plain_greedy() && resident_->supports_gpu_embedding()) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const bool is_uma = !hp || hp->gpu_profile().caps.is_uma;
        const std::size_t past = kv_cache_.seq_len();
        std::uint64_t ops = 0, rows = 0;
        Result<std::size_t> r = fail(ErrorCode::InternalError, "");
        {
            ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
            r = resident_->forward_tokens_greedy(tokens, past, ops, rows);
        }
        if (r) {
            kv_cache_.advance(seq);
            executed_ = strategy::Placement::GpuResident;
            if (hp) hp->record_resident_forward(ops, rows);
            rng_.seed(sampling.seed);
            record_recent_token(0, *r);
            return *r;
        }
    }

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);
    maybe_scale_embeddings(seq);

    if (res_ready && placement_.mode == hal::PlacementMode::GpuResidentFull) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const bool is_uma = !hp || hp->gpu_profile().caps.is_uma;
        const std::size_t past = kv_cache_.seq_len();
        std::uint64_t ops = 0, rows = 0;
        if (sampling.is_plain_greedy()) {
            Result<std::size_t> r = fail(ErrorCode::InternalError, "");
            {
                ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
                r = resident_->forward_greedy(hidden_.data(), seq, past, ops, rows);
            }
            if (r) {
                kv_cache_.advance(seq);
                executed_ = strategy::Placement::GpuResident;
                if (hp) hp->record_resident_forward(ops, rows);
                rng_.seed(sampling.seed);
                record_recent_token(0, *r);
                return *r;
            }
        } else {
            const std::size_t V = cfg_.vocab_size;
            if (logits_scratch_.size() < V) logits_scratch_.resize(V);
            std::array<std::size_t, 1> sl{seq}, pl{past};
            Status st = fail(ErrorCode::InternalError, "");
            {
                ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
                st = resident_->forward_logits(hidden_.data(), sl, pl, logits_scratch_.data(), ops, rows);
            }
            if (st) {
                kv_cache_.advance(seq);
                executed_ = strategy::Placement::GpuResident;
                if (hp) hp->record_resident_forward(ops, rows);
                rng_.seed(sampling.seed);
                std::size_t tok = lm_head_.sample_from_logits(
                    std::span<const float>(logits_scratch_.data(), V), sampling, rng_, recent_tokens_[0], generated_recent(0));
                record_recent_token(0, tok);
                return tok;
            }
        }
    }

    bool ran_layers = false;
    if (res_ready && placement_.mode == hal::PlacementMode::GpuPrefillCpuDecode &&
        kv_cache_.dtype() == KvCacheDtype::BF16 && seq >= live_prefill_min_seq(planner, placement_, strategy_.has_value())) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const bool is_uma = !hp || hp->gpu_profile().caps.is_uma;
        const std::size_t past = kv_cache_.seq_len();
        bool kv_ok = true;
        if (past > gpu_kv_len_) {
            kv_ok = static_cast<bool>(resident_->import_kv_from_host(kv_cache_, gpu_kv_len_, past - gpu_kv_len_, 0));
            if (kv_ok) gpu_kv_len_ = past;
        }
        if (kv_ok) {
            std::array<std::size_t, 1> sl{seq}, pl{past};
            std::uint64_t ops = 0, rows = 0;
            Status st = fail(ErrorCode::InternalError, "");
            const auto t_gpu0 = std::chrono::steady_clock::now();
            {
                ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
                st = resident_->forward_layers(hidden_.data(), hidden_.data(), sl, pl, ops, rows);
            }
            if (st) {
                kv_cache_.advance(seq);
                gpu_kv_len_ = past + seq;
                if (hp) {
                    hp->record_resident_forward(ops, rows);
                    // Closed loop: measured GPU prefill vs the placement cost model (KV export timed later)
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_gpu0).count();
                    hp->record_phase(hal::DeviceClass::GPU, us,
                                     hp->predict_prefill_us(placement_, hal::DeviceClass::GPU, seq, past, false));
                }
                ran_layers = true;
                executed_ = strategy::Placement::GpuPrefillCpuDecode;
            } else {
                // A failed forward may have overwritten the embeddings: rebuild them for the CPU path
                fallback_reason_ = "GPU prefill failed, ran on the CPU: " + st.error().message;
                embedding_.lookup(tokens, hidden);
                maybe_scale_embeddings(seq);
            }
        }
    }

    std::size_t last_chunk_len = seq;
    if (!ran_layers) {
        sync_gpu_kv_to_cpu(0);
        const std::size_t cpu_past0 = kv_cache_.seq_len();
        const auto t_cpu0 = std::chrono::steady_clock::now();
        if (const std::size_t piece = cpu_prompt_piece(planner.hw(), cfg_.intermediate_size, seq); seq > piece) {
            for (std::size_t off = 0; off < seq; off += piece) {
                const std::size_t cur = std::min(piece, seq - off);
                mdspan2d<bf16> chunk_h(hidden_.data(), cur, H);
                embedding_.lookup(tokens.subspan(off, cur), chunk_h);
                maybe_scale_embeddings(cur);
                run_layers(cur, planner, pool);
                last_chunk_len = cur;
            }
        } else {
            run_layers(seq, planner, pool);
        }
        if (auto st = check_kv(); !st) return std::unexpected(st.error());
        cpu_kv_len_ = kv_cache_.seq_len();
        record_cpu_prefill_phase(planner, placement_, seq, cpu_past0, t_cpu0);
    }

    // One row, like a decode step: same planner, so a CPU-decode plan does not split it across devices
    const RuntimePlanner& last_planner = cpu_decode_planner_ ? *cpu_decode_planner_ : planner;
    mdspan2d<const bf16> last_in_2d(hidden_.data() + (last_chunk_len - 1) * H, 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, last_planner, pool);

    rng_.seed(sampling.seed);
    const std::size_t tok = pick_token(sampling, last_planner, pool);
    record_recent_token(0, tok);
    return tok;
}

Result<std::vector<std::size_t>> Qwen2Model::prefill_batch(
    std::span<const std::span<const std::size_t>> sequences,
    const SamplingParams& sampling,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    const std::size_t B = sequences.size();
    if (B == 0) return std::vector<std::size_t>{};
    if (B == 1) {
        auto r = prefill(sequences[0], sampling, planner, pool);
        if (!r) return std::unexpected(r.error());
        return std::vector<std::size_t>{*r};
    }

    ensure_batch_capacity(B);
    std::vector<std::size_t> seq_lens(B);
    std::size_t total_tok = 0;
    for (std::size_t b = 0; b < B; ++b) {
        if (sequences[b].empty()) return fail(ErrorCode::InvalidArgument, "Empty sequence in prefill_batch");
        if (kv_cache_.seq_len(b) + sequences[b].size() > kv_cache_.max_seq_len()) {
            return fail(ErrorCode::InvalidDimension, "Batch prompt exceeds KV cache capacity");
        }
        seq_lens[b] = sequences[b].size();
        total_tok += seq_lens[b];
    }

    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(total_tok);
    if (recent_tokens_.size() < B) recent_tokens_.resize(B);
    for (std::size_t b = 0; b < B; ++b) {
        recent_tokens_[b].clear();
        for (std::size_t t : sequences[b]) record_recent_token(b, t);
        mark_prompt_end(b);
    }

    std::size_t off = 0;
    for (std::size_t b = 0; b < B; ++b) {
        embedding_.lookup(sequences[b], mdspan2d<bf16>(hidden_.data() + off * H, seq_lens[b], H));
        off += seq_lens[b];
    }
    maybe_scale_embeddings(total_tok);

    if (ensure_resident_ready(planner) && placement_.mode == hal::PlacementMode::GpuResidentFull &&
        resident_->ensure_batch_capacity(B)) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        std::vector<std::size_t> past_lens(B);
        for (std::size_t b = 0; b < B; ++b) past_lens[b] = kv_cache_.seq_len(b);
        std::uint64_t ops = 0, rows = 0;
        if (sampling.is_plain_greedy()) {
            auto r = resident_->forward_batch_greedy(hidden_.data(), seq_lens, past_lens, ops, rows);
            if (r) {
                for (std::size_t b = 0; b < B; ++b) {
                    kv_cache_.advance(seq_lens[b], b);
                    record_recent_token(b, (*r)[b]);
                }
                if (hp) hp->record_resident_forward(ops, rows);
                rng_.seed(sampling.seed);
                return *r;
            }
        } else {
            const std::size_t V = cfg_.vocab_size;
            if (logits_scratch_.size() < B * V) logits_scratch_.resize(B * V);
            if (resident_->forward_logits(hidden_.data(), seq_lens, past_lens, logits_scratch_.data(), ops, rows)) {
                for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(seq_lens[b], b);
                if (hp) hp->record_resident_forward(ops, rows);
                rng_.seed(sampling.seed);
                std::vector<std::size_t> next_tokens(B);
                for (std::size_t b = 0; b < B; ++b) {
                    next_tokens[b] = lm_head_.sample_from_logits(
                        std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b], generated_recent(b));
                    record_recent_token(b, next_tokens[b]);
                }
                return next_tokens;
            }
        }
    }

    run_layers_batch(seq_lens, planner, pool);

    // Gather last hidden token of each batch sequence into `delta_buf_[0..B, H]` -> `final_norm_` -> `norm_buf_[0..B, H]`
    off = 0;
    for (std::size_t b = 0; b < B; ++b) {
        std::size_t last_idx = off + seq_lens[b] - 1;
        std::memcpy(delta_buf_.data() + b * H, hidden_.data() + last_idx * H, H * sizeof(bf16));
        off += seq_lens[b];
    }
    final_norm_.forward(mdspan2d<const bf16>(delta_buf_.data(), B, H),
                        mdspan2d<bf16>(norm_buf_.data(), B, H), planner, pool);

    rng_.seed(sampling.seed);
    std::vector<std::size_t> next_tokens(B);
    if (sampling.is_plain_greedy()) {
        lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), B, H), next_tokens, planner, pool);
        for (std::size_t b = 0; b < B; ++b) record_recent_token(b, next_tokens[b]);
        return next_tokens;
    }

    const std::size_t V = cfg_.vocab_size;
    if (logits_scratch_.size() < B * V) logits_scratch_.resize(B * V);
    lm_head_.forward_batch_logits(mdspan2d<const bf16>(norm_buf_.data(), B, H),
                                  mdspan2d<float>(logits_scratch_.data(), B, V), planner, pool);
    apply_final_softcap(std::span<float>(logits_scratch_.data(), B * V));
    for (std::size_t b = 0; b < B; ++b) {
        next_tokens[b] = lm_head_.sample_from_logits(
            std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b], generated_recent(b));
        record_recent_token(b, next_tokens[b]);
    }
    return next_tokens;
}

Result<std::size_t> Qwen2Model::prefill_multimodal(
    std::span<const std::size_t> tokens,
    mdspan2d<const bf16> image_patches,
    std::array<std::size_t, 3> grid_thw,
    const SamplingParams& sampling,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    if (!vision_.valid() || image_patches.empty()) {
        return prefill(tokens, sampling, planner, pool);
    }
    if (tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty prompt tokens");
    if (kv_cache_.seq_len() + tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Prompt exceeds KV cache capacity");
    }

    const std::size_t seq = tokens.size();
    const std::size_t H   = cfg_.hidden_size;
    ensure_hidden_scratch(seq);
    cpu_kv_only_seq_ = true;
    if (recent_tokens_.empty()) recent_tokens_.resize(1);
    recent_tokens_[0].clear();
    for (std::size_t t : tokens) record_recent_token(0, t);
    mark_prompt_end(0);

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);
    maybe_scale_embeddings(seq);

    aligned_vector<bf16> vis_embeds = vision_.encode(image_patches, grid_thw, planner, pool);
    const std::size_t num_vis = vis_embeds.size() / H;

    const std::size_t sm = std::max<std::size_t>(1, cfg_.vision.spatial_merge_size);
    const std::size_t mh = std::max<std::size_t>(1, grid_thw[1] / sm);
    const std::size_t mw = std::max<std::size_t>(1, grid_thw[2] / sm);

    std::vector<std::array<std::size_t, 3>> pos3d(seq);
    std::size_t vis_idx = 0;
    std::size_t text_pos = kv_cache_.seq_len();
    std::size_t img_base_pos = 0;

    for (std::size_t i = 0; i < seq; ++i) {
        if ((tokens[i] == cfg_.image_token_id || tokens[i] == cfg_.video_token_id) && vis_idx < num_vis) {
            if (vis_idx == 0) img_base_pos = text_pos;
            std::memcpy(hidden_.data() + i * H, vis_embeds.data() + vis_idx * H, H * sizeof(bf16));
            std::size_t pt = vis_idx / (mh * mw);
            std::size_t rem = vis_idx % (mh * mw);
            std::size_t ph = rem / mw;
            std::size_t pw = rem % mw;
            pos3d[i] = {img_base_pos + pt, img_base_pos + ph, img_base_pos + pw};
            ++vis_idx;
            if (vis_idx == num_vis) {
                text_pos = img_base_pos + std::max({grid_thw[0], mh, mw});
            }
        } else {
            pos3d[i] = {text_pos, text_pos, text_pos};
            ++text_pos;
        }
    }

    run_layers(seq, planner, pool, pos3d);

    // One row, like a decode step: same planner, so a CPU-decode plan does not split it across devices
    const RuntimePlanner& last_planner = cpu_decode_planner_ ? *cpu_decode_planner_ : planner;
    mdspan2d<const bf16> last_in_2d(hidden_.data() + (seq - 1) * H, 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, last_planner, pool);

    rng_.seed(sampling.seed);
    const std::size_t tok = pick_token(sampling, last_planner, pool);
    record_recent_token(0, tok);
    return tok;
}

Result<std::size_t> Qwen2Model::decode_next(
    std::size_t token_id,
    const SamplingParams& sampling,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    if (kv_cache_.seq_len() + 1 > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "KV cache full");
    }

    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(1);
    if (recent_tokens_.empty()) recent_tokens_.resize(1);
    if (recent_tokens_[0].empty() || recent_tokens_[0].back() != token_id) {
        record_recent_token(0, token_id);
    }

    if (!cpu_kv_only_seq_ && ensure_resident_ready(planner) &&
        placement_.mode == hal::PlacementMode::GpuResidentFull &&
        sampling.is_plain_greedy() && resident_->supports_gpu_embedding()) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const bool is_uma = !hp || hp->gpu_profile().caps.is_uma;
        const std::size_t past = kv_cache_.seq_len();
        std::uint64_t ops = 0, rows = 0;
        std::array<std::size_t, 1> tok_arr{token_id};
        Result<std::size_t> r = fail(ErrorCode::InternalError, "");
        {
            ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
            r = resident_->forward_tokens_greedy(tok_arr, past, ops, rows);
        }
        if (r) {
            kv_cache_.advance(1);
            if (hp) hp->record_resident_forward(ops, rows);
            record_recent_token(0, *r);
            return *r;
        }
    }

    embedding_.lookup_single(token_id, std::span<bf16>(hidden_.data(), H));
    maybe_scale_embeddings(1);

    if (!cpu_kv_only_seq_ && ensure_resident_ready(planner) &&
        placement_.mode == hal::PlacementMode::GpuResidentFull) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const bool is_uma = !hp || hp->gpu_profile().caps.is_uma;
        const std::size_t past = kv_cache_.seq_len();
        std::uint64_t ops = 0, rows = 0;
        if (sampling.is_plain_greedy()) {
            Result<std::size_t> r = fail(ErrorCode::InternalError, "");
            {
                ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
                r = resident_->forward_greedy(hidden_.data(), 1, past, ops, rows);
            }
            if (r) {
                kv_cache_.advance(1);
                if (hp) hp->record_resident_forward(ops, rows);
                record_recent_token(0, *r);
                return *r;
            }
        } else {
            const std::size_t V = cfg_.vocab_size;
            if (logits_scratch_.size() < V) logits_scratch_.resize(V);
            std::array<std::size_t, 1> sl{1}, pl{past};
            Status st = fail(ErrorCode::InternalError, "");
            {
                ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
                st = resident_->forward_logits(hidden_.data(), sl, pl, logits_scratch_.data(), ops, rows);
            }
            if (st) {
                kv_cache_.advance(1);
                if (hp) hp->record_resident_forward(ops, rows);
                std::size_t tok = lm_head_.sample_from_logits(
                    std::span<const float>(logits_scratch_.data(), V), sampling, rng_, recent_tokens_[0], generated_recent(0));
                record_recent_token(0, tok);
                return tok;
            }
        }
    }

    sync_gpu_kv_to_cpu(0);
    const auto& decode_planner = cpu_decode_planner_ ? *cpu_decode_planner_ : planner;
    run_layers(1, decode_planner, pool);
    if (auto st = check_kv(); !st) return std::unexpected(st.error());
    cpu_kv_len_ = kv_cache_.seq_len();

    mdspan2d<const bf16> last_in_2d(hidden_.data(), 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, decode_planner, pool);

    const std::size_t tok = pick_token(sampling, decode_planner, pool);
    if (cpu_decode_planner_) {
        if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr()))
            hp->record_forward_totals(cpu_decode_ops_, cpu_decode_rows_);
    }
    record_recent_token(0, tok);
    return tok;
}

Result<std::vector<std::size_t>> Qwen2Model::decode_batch(
    std::span<const std::size_t> tokens,
    const SamplingParams& sampling,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    const std::size_t B = tokens.size();
    if (B == 0) return std::vector<std::size_t>{};
    if (B == 1) {
        auto r = decode_next(tokens[0], sampling, planner, pool);
        if (!r) return std::unexpected(r.error());
        return std::vector<std::size_t>{*r};
    }

    ensure_batch_capacity(B);
    for (std::size_t b = 0; b < B; ++b) {
        if (kv_cache_.seq_len(b) + 1 > kv_cache_.max_seq_len()) {
            return fail(ErrorCode::InvalidDimension, "KV cache full in decode_batch");
        }
    }

    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(B);
    if (recent_tokens_.size() < B) recent_tokens_.resize(B);
    for (std::size_t b = 0; b < B; ++b) {
        if (recent_tokens_[b].empty() || recent_tokens_[b].back() != tokens[b]) {
            record_recent_token(b, tokens[b]);
        }
    }
    embedding_.lookup(tokens, mdspan2d<bf16>(hidden_.data(), B, H));
    maybe_scale_embeddings(B);

    std::vector<std::size_t> ones(B, 1);
    if (!cpu_kv_only_seq_ && ensure_resident_ready(planner) &&
        placement_.mode == hal::PlacementMode::GpuResidentFull &&
        resident_->ensure_batch_capacity(B)) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        std::vector<std::size_t> past_lens(B);
        for (std::size_t b = 0; b < B; ++b) past_lens[b] = kv_cache_.seq_len(b);
        std::uint64_t ops = 0, rows = 0;
        if (sampling.is_plain_greedy()) {
            auto r = resident_->forward_batch_greedy(hidden_.data(), ones, past_lens, ops, rows);
            if (r) {
                for (std::size_t b = 0; b < B; ++b) {
                    kv_cache_.advance(1, b);
                    record_recent_token(b, (*r)[b]);
                }
                if (hp) hp->record_resident_forward(ops, rows);
                return *r;
            }
        } else {
            const std::size_t V = cfg_.vocab_size;
            if (logits_scratch_.size() < B * V) logits_scratch_.resize(B * V);
            if (resident_->forward_logits(hidden_.data(), ones, past_lens, logits_scratch_.data(), ops, rows)) {
                for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(1, b);
                if (hp) hp->record_resident_forward(ops, rows);
                std::vector<std::size_t> next_tokens(B);
                for (std::size_t b = 0; b < B; ++b) {
                    next_tokens[b] = lm_head_.sample_from_logits(
                        std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b], generated_recent(b));
                    record_recent_token(b, next_tokens[b]);
                }
                return next_tokens;
            }
        }
    }

    run_layers_batch(ones, planner, pool);
    if (auto st = check_kv(); !st) return std::unexpected(st.error());

    final_norm_.forward(mdspan2d<const bf16>(hidden_.data(), B, H),
                        mdspan2d<bf16>(norm_buf_.data(), B, H), planner, pool);

    std::vector<std::size_t> next_tokens(B);
    if (sampling.is_plain_greedy()) {
        lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), B, H), next_tokens, planner, pool);
        for (std::size_t b = 0; b < B; ++b) record_recent_token(b, next_tokens[b]);
        return next_tokens;
    }

    const std::size_t V = cfg_.vocab_size;
    if (logits_scratch_.size() < B * V) logits_scratch_.resize(B * V);
    lm_head_.forward_batch_logits(mdspan2d<const bf16>(norm_buf_.data(), B, H),
                                  mdspan2d<float>(logits_scratch_.data(), B, V), planner, pool);
    apply_final_softcap(std::span<float>(logits_scratch_.data(), B * V));
    for (std::size_t b = 0; b < B; ++b) {
        next_tokens[b] = lm_head_.sample_from_logits(
            std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b], generated_recent(b));
        record_recent_token(b, next_tokens[b]);
    }
    return next_tokens;
}

Result<std::vector<std::size_t>> Qwen2Model::forward_verify_batch(
    std::span<const std::size_t> batch_tokens,
    const SamplingParams& sampling,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    if (batch_tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty verify batch");
    if (kv_cache_.seq_len() + batch_tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Verify batch exceeds KV cache capacity");
    }

    const std::size_t M = batch_tokens.size();
    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(M);
    if (recent_tokens_.empty()) recent_tokens_.resize(1);
    if (recent_tokens_[0].empty() || recent_tokens_[0].back() != batch_tokens[0]) record_recent_token(0, batch_tokens[0]);
    // Keeps the tokens up to the first that differs from its guess
    const auto accept = [&](std::vector<std::size_t>& out, std::size_t tok) {
        out.push_back(tok);
        record_recent_token(0, tok);
        return out.size() < M && tok == batch_tokens[out.size()];
    };

    embedding_.lookup(batch_tokens, mdspan2d<bf16>(hidden_.data(), M, H));
    maybe_scale_embeddings(M);
    if (!cpu_kv_only_seq_ && ensure_resident_ready(planner) &&
        placement_.mode == hal::PlacementMode::GpuResidentFull &&
        sampling.is_plain_greedy()) {
        std::uint64_t ops = 0, rows = 0;
        if (auto res = resident_->forward_verify_greedy(hidden_.data(), M, kv_cache_.seq_len(), ops, rows)) {
            kv_cache_.advance(M);
            if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr())) {
                hp->record_resident_forward(ops, rows);
            }
            std::vector<std::size_t> kept;
            for (const std::size_t tok : *res) if (!accept(kept, tok)) break;
            return kept;
        }
    }
    sync_gpu_kv_to_cpu(0);
    const auto& decode_planner = cpu_decode_planner_ ? *cpu_decode_planner_ : planner;
    run_layers(M, decode_planner, pool, {}, true);
    if (auto st = check_kv(); !st) return std::unexpected(st.error());
    cpu_kv_len_ = kv_cache_.seq_len();

    final_norm_.forward(mdspan2d<const bf16>(hidden_.data(), M, H),
                        mdspan2d<bf16>(norm_buf_.data(), M, H), decode_planner, pool);

    std::vector<std::size_t> kept;
    if (sampling.is_plain_greedy()) {
        std::vector<std::size_t> best(M);
        lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), M, H), best, decode_planner, pool);
        for (const std::size_t tok : best) if (!accept(kept, tok)) break;
        return kept;
    }

    const std::size_t V = cfg_.vocab_size;
    if (logits_scratch_.size() < M * V) logits_scratch_.resize(M * V);
    lm_head_.forward_batch_logits(mdspan2d<const bf16>(norm_buf_.data(), M, H),
                                  mdspan2d<float>(logits_scratch_.data(), M, V),
                                  decode_planner, pool);
    apply_final_softcap(std::span<float>(logits_scratch_.data(), M * V));
    for (std::size_t m = 0; m < M; ++m) // one after the other: penalties depend on the tokens before, and rejected rows draw no numbers
        if (!accept(kept, lm_head_.sample_from_logits(std::span<const float>(logits_scratch_.data() + m * V, V), sampling, rng_,
                                                      recent_tokens_[0], generated_recent(0)))) break;
    return kept;
}

Result<aligned_vector<float>> Qwen2Model::forward_logits(
    std::span<const std::size_t> tokens,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    if (tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty tokens");
    if (kv_cache_.seq_len() + tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Sequence exceeds KV cache capacity");
    }

    const std::size_t seq = tokens.size();
    const std::size_t H   = cfg_.hidden_size;
    ensure_hidden_scratch(seq);

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);
    maybe_scale_embeddings(seq);
    const bool res_ready = !cpu_kv_only_seq_ && ensure_resident_ready(planner);
    if (res_ready && placement_.mode == hal::PlacementMode::GpuResidentFull) {
        aligned_vector<float> logits(cfg_.vocab_size);
        std::array<std::size_t, 1> sl{seq}, pl{kv_cache_.seq_len()};
        std::uint64_t ops = 0, rows = 0;
        if (resident_->forward_logits(hidden_.data(), sl, pl, logits.data(), ops, rows)) {
            kv_cache_.advance(seq);
            if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr())) {
                hp->record_resident_forward(ops, rows);
            }
            return logits;
        }
    }
    bool ran_layers = false;
    if (res_ready && placement_.mode == hal::PlacementMode::GpuPrefillCpuDecode &&
        kv_cache_.dtype() == KvCacheDtype::BF16 && seq >= live_prefill_min_seq(planner, placement_, strategy_.has_value())) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const bool is_uma = !hp || hp->gpu_profile().caps.is_uma;
        const std::size_t past = kv_cache_.seq_len();
        bool kv_ok = true;
        if (past > gpu_kv_len_) {
            kv_ok = static_cast<bool>(resident_->import_kv_from_host(kv_cache_, gpu_kv_len_, past - gpu_kv_len_, 0));
            if (kv_ok) gpu_kv_len_ = past;
        }
        if (kv_ok) {
            std::array<std::size_t, 1> sl{seq}, pl{past};
            std::uint64_t ops = 0, rows = 0;
            Status st = fail(ErrorCode::InternalError, "");
            const auto t_gpu0 = std::chrono::steady_clock::now();
            {
                ThreadPool::ScopedAccelYield yield_guard(pool, is_uma);
                st = resident_->forward_layers(hidden_.data(), hidden_.data(), sl, pl, ops, rows);
            }
            if (st) {
                kv_cache_.advance(seq);
                gpu_kv_len_ = past + seq;
                if (hp) {
                    hp->record_resident_forward(ops, rows);
                    // Closed loop: measured GPU prefill vs the placement cost model (KV export timed later)
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_gpu0).count();
                    hp->record_phase(hal::DeviceClass::GPU, us,
                                     hp->predict_prefill_us(placement_, hal::DeviceClass::GPU, seq, past, false));
                }
                ran_layers = true;
            }
        }
    }
    std::size_t last_chunk_len = seq;
    if (!ran_layers) {
        sync_gpu_kv_to_cpu(0);
        const std::size_t cpu_past0 = kv_cache_.seq_len();
        const auto t_cpu0 = std::chrono::steady_clock::now();
        if (const std::size_t piece = cpu_prompt_piece(planner.hw(), cfg_.intermediate_size, seq); seq > piece) {
            for (std::size_t off = 0; off < seq; off += piece) {
                const std::size_t cur = std::min(piece, seq - off);
                mdspan2d<bf16> chunk_h(hidden_.data(), cur, H);
                embedding_.lookup(tokens.subspan(off, cur), chunk_h);
                maybe_scale_embeddings(cur);
                run_layers(cur, planner, pool);
                last_chunk_len = cur;
            }
        } else {
            run_layers(seq, planner, pool);
        }
        cpu_kv_len_ = kv_cache_.seq_len();
        record_cpu_prefill_phase(planner, placement_, seq, cpu_past0, t_cpu0);
    }

    // One row, like a decode step: same planner, so a CPU-decode plan does not split it across devices
    const RuntimePlanner& last_planner = cpu_decode_planner_ ? *cpu_decode_planner_ : planner;
    mdspan2d<const bf16> last_in_2d(hidden_.data() + (last_chunk_len - 1) * H, 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, last_planner, pool);

    aligned_vector<float> logits(cfg_.vocab_size);
    lm_head_.forward_logits(std::span<const bf16>(norm_buf_.data(), H),
                            std::span<float>(logits.data(), logits.size()),
                            last_planner, pool);
    apply_final_softcap(std::span<float>(logits.data(), logits.size()));
    return logits;
}

Result<aligned_vector<bf16>> Qwen2Model::encode_hidden_states(
    std::span<const std::size_t> tokens,
    mdspan2d<const bf16> image_patches,
    std::array<std::size_t, 3> grid_thw,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    if (tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty conditioning tokens");
    reset();
    if (tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Conditioning sequence exceeds max_seq_len");
    }

    const std::size_t seq = tokens.size();
    const std::size_t H   = cfg_.hidden_size;
    ensure_hidden_scratch(seq);

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);
    maybe_scale_embeddings(seq);

    if (vision_.valid() && !image_patches.empty()) {
        aligned_vector<bf16> vis_embeds = vision_.encode(image_patches, grid_thw, planner, pool);
        const std::size_t num_vis = vis_embeds.size() / H;
        const std::size_t sm = std::max<std::size_t>(1, cfg_.vision.spatial_merge_size);
        const std::size_t mh = std::max<std::size_t>(1, grid_thw[1] / sm);
        const std::size_t mw = std::max<std::size_t>(1, grid_thw[2] / sm);

        std::vector<std::array<std::size_t, 3>> pos3d(seq);
        std::size_t vis_idx = 0, text_pos = 0, img_base_pos = 0;
        for (std::size_t i = 0; i < seq; ++i) {
            if ((tokens[i] == cfg_.image_token_id || tokens[i] == cfg_.video_token_id) && vis_idx < num_vis) {
                if (vis_idx == 0) img_base_pos = text_pos;
                std::memcpy(hidden_.data() + i * H, vis_embeds.data() + vis_idx * H, H * sizeof(bf16));
                std::size_t pt = vis_idx / (mh * mw);
                std::size_t rem = vis_idx % (mh * mw);
                pos3d[i] = {img_base_pos + pt, img_base_pos + (rem / mw), img_base_pos + (rem % mw)};
                ++vis_idx;
                if (vis_idx == num_vis) text_pos = img_base_pos + std::max({grid_thw[0], mh, mw});
            } else {
                pos3d[i] = {text_pos, text_pos, text_pos};
                ++text_pos;
            }
        }
        run_layers(seq, planner, pool, pos3d);
    } else {
        run_layers(seq, planner, pool);
    }

    aligned_vector<bf16> out(seq * H);
    final_norm_.forward(mdspan2d<const bf16>(hidden_.data(), seq, H),
                        mdspan2d<bf16>(out.data(), seq, H), planner, pool);
    reset();
    return out;
}

void Qwen2Model::reset() noexcept {
    kv_cache_.reset();
    mla_cache_.reset();
    if (resident_) resident_->reset();
    for (auto& st : dn_states_) st.reset();
    for (auto& rt : recent_tokens_) rt.clear();
    paged_recent_tokens_.clear();
    cpu_kv_only_seq_ = false;
    paged_kv_on_gpu_ = false;
    device_slots_    = 0;
    kv_lost_         = false;
    gpu_kv_len_      = 0;
    cpu_kv_len_      = 0;
}

// Prompt lengths that every weight of the model runs with the same kernels
std::size_t Qwen2Model::prompt_class(std::size_t prompt_tokens, const RuntimePlanner& planner) const {
    std::array<bool, kNumWeightFormats> used{};
    for_each_weight([&](const QuantLinearWeight& w, std::size_t, WeightUse use) {
        if (use != WeightUse::Multiply || !w.valid()) return;
        const void* p = planner.cpu_weights_prepared() ? planner.resolve_cpu_vnni(&w, prompt_tokens, nullptr) : &w;
        used[static_cast<std::size_t>(static_cast<const QuantLinearWeight*>(p)->format)] = true;
    });
    const tile::TileKernel* k = tile::active_kernel();
    std::size_t passed = prompt_tokens >= tile::kMinQueries ? 1 : 0; // thresholds at or below this length: equal counts, equal decisions
    for (std::size_t f = 0; k != nullptr && f < used.size(); ++f) passed += used[f] && prompt_tokens >= tile::min_prompt_rows(*k, static_cast<WeightFormat>(f));
    return passed;
}

std::size_t Qwen2Model::reserve_slots(std::size_t wanted, const RuntimePlanner& planner_in) {
    const RuntimePlanner& planner = route(planner_in);
    device_slots_ = 0;
    if (!dn_states_.empty() || num_mla_layers_ > 0 || !ensure_resident_ready(planner) ||
        placement_.mode != hal::PlacementMode::GpuResidentFull || !resident_) return 0;
    device_slots_ = resident_->reserve_slots(wanted);
    return device_slots_;
}

Status Qwen2Model::copy_slot(std::size_t from, std::size_t to, std::size_t tokens) {
    if (device_slots_ == 0 || !resident_) return fail(ErrorCode::NotInitialized, "No serving slots");
    return resident_->copy_slot(from, to, tokens);
}

Result<std::vector<std::size_t>> Qwen2Model::forward_paged_batch(
    std::span<const std::size_t> tokens_packed,
    std::span<const std::size_t> seq_lens,
    std::span<const std::size_t> past_lens,
    std::span<const std::uint32_t> block_tables,
    std::size_t max_blocks_per_seq,
    PagedKVCache& paged_kv,
    std::span<const SamplingParams> sampling,
    std::span<ServedSequence* const> sequences,
    const RuntimePlanner& planner_in,
    ThreadPool& pool)
{
    const RuntimePlanner& planner = route(planner_in);
    executed_ = strategy::Placement::CpuOnly;
    if (!dn_states_.empty() || num_mla_layers_ > 0) {
        return fail(ErrorCode::UnsupportedModel, "Hybrid DeltaNet / MLA models do not support PagedAttention");
    }
    const std::size_t B = seq_lens.size();
    const std::size_t total_tok = tokens_packed.size();
    if (B == 0 || total_tok == 0 || past_lens.size() != B) {
        return std::vector<std::size_t>{};
    }
    for (std::size_t s : seq_lens) {
        if (s == 0) return fail(ErrorCode::InvalidArgument, "Empty seq_len in forward_paged_batch");
    }
    if (tokens_packed.size() != total_tok) {
        return fail(ErrorCode::InvalidArgument, "tokens_packed size mismatch in forward_paged_batch");
    }
    if (max_blocks_per_seq > 0 && block_tables.size() < B * max_blocks_per_seq) {
        return fail(ErrorCode::InvalidDimension, "block_tables truncated in forward_paged_batch");
    }

    if (sampling.size() > 1 && sampling.size() != B) {
        return fail(ErrorCode::InvalidArgument, "sampling must hold one entry per sequence in forward_paged_batch");
    }
    if (!sequences.empty() && sequences.size() != B) {
        return fail(ErrorCode::InvalidArgument, "sequences must hold one entry per sequence in forward_paged_batch");
    }
    static const SamplingParams kGreedy{};
    const auto sampling_of = [&](std::size_t b) -> const SamplingParams& {
        return sampling.empty() ? kGreedy : sampling[sampling.size() == 1 ? 0 : b];
    };

    auto seq_key_for = [&](std::size_t b) noexcept -> std::uint32_t {
        return (max_blocks_per_seq > 0) ? block_tables[b * max_blocks_per_seq] : static_cast<std::uint32_t>(b);
    };
    // Every token is recorded once, when it is fed to the model
    auto push_paged_recent = [&](std::uint32_t skey, std::size_t tok) {
        auto& v = paged_recent_tokens_[skey];
        v.push_back(tok);
        if (v.size() > 256) v.erase(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() - 256));
    };

    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(total_tok);
    if (sequences.empty()) {
        std::size_t tok_off = 0;
        for (std::size_t b = 0; b < B; ++b) {
            const std::uint32_t skey = seq_key_for(b);
            if (past_lens[b] == 0) {
                paged_recent_tokens_[skey].clear();
                paged_generated_tokens_[skey].clear();
                paged_rng_[skey].seed(sampling_of(b).seed);
            }
            for (std::size_t j = 0; j < seq_lens[b]; ++j) {
                push_paged_recent(skey, tokens_packed[tok_off + j]);
            }
            tok_off += seq_lens[b];
        }
    }
    const bool is_greedy = std::all_of(sampling.begin(), sampling.end(), [](const SamplingParams& s) { return s.is_plain_greedy(); });
    // Only the last token of a sequence that wants one goes through the LM head, and the guesses that are checked
    struct OutRow { std::size_t seq, row; };
    std::vector<OutRow> out;
    for (std::size_t b = 0, off = 0; b < B; ++b) {
        off += seq_lens[b];
        if (!sequences.empty() && !sequences[b]->wants_token) continue;
        const std::size_t guesses = sequences.empty() ? 0 : std::min(sequences[b]->guesses, seq_lens[b] - 1);
        for (std::size_t j = 0; j <= guesses; ++j) out.push_back({b, off - 1 - guesses + j});
        if (!sequences.empty()) sequences[b]->tokens.clear();
    }
    const std::size_t rows = out.size(), V = cfg_.vocab_size;
    std::vector<std::size_t> next_tokens(B, 0), best; // `best`: most likely token of every row of `out`, if a device computed it

    const bool on_device = device_slots_ > 0 && resident_;
    if (!on_device || !resident_->supports_gpu_embedding()) {
        embedding_.lookup(tokens_packed, mdspan2d<bf16>(hidden_.data(), total_tok, H));
        maybe_scale_embeddings(total_tok);
    }
    if (on_device) {
        std::vector<std::size_t> slots(B), out_rows(rows);
        for (std::size_t b = 0; b < B; ++b) slots[b] = sequences.empty() ? b : sequences[b]->slot;
        for (std::size_t i = 0; i < rows; ++i) out_rows[i] = out[i].row;
        std::uint64_t ops = 0, linear_rows = 0;
        auto r = resident_->forward_slots({tokens_packed, hidden_.data(), slots, seq_lens, past_lens, out_rows, !is_greedy}, ops, linear_rows);
        if (!r) return std::unexpected(r.error()); // the keys and values are only there: no other path can go on
        executed_ = strategy::Placement::GpuResident;
        if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr())) hp->record_resident_forward(ops, linear_rows);
        best = std::move(r->best);
        if (!is_greedy && rows > 0) {
            if (logits_scratch_.size() < rows * V) logits_scratch_.resize(rows * V);
            std::memcpy(logits_scratch_.data(), r->logits, rows * V * sizeof(float));
            apply_final_softcap(std::span<float>(logits_scratch_.data(), rows * V));
        }
    } else {
    bool any_past = false;
    for (std::size_t p : past_lens) if (p > 0) { any_past = true; break; }
    if (!is_greedy && !any_past) paged_kv_on_gpu_ = false;
    if (paged_kv_on_gpu_ && !is_greedy && any_past) {
        return fail(ErrorCode::UnsupportedDtype, "Cannot mix non-greedy sampling mid-sequence with GPU paged KV");
    }
    paged_kv.allocate_storage(); // the CPU, or the fallback to it

    if (!cpu_kv_only_seq_ && is_greedy && (paged_kv_on_gpu_ || !any_past) &&
        ensure_resident_ready(planner) &&
        placement_.mode == hal::PlacementMode::GpuResidentFull &&
        resident_ && resident_->supports_paged_kv())
    {
        if (!gpu_paged_kv_ready_) {
            if (resident_->init_paged_kv(paged_kv.total_blocks(), paged_kv.block_size())) {
                paged_kv.set_on_cow_copy([res = resident_.get()](std::uint32_t s, std::uint32_t d) {
                    (void)res->copy_paged_block(s, d);
                });
                gpu_paged_kv_ready_ = true;
            }
        }
        if (gpu_paged_kv_ready_) {
            std::uint64_t ops = 0, linear_rows = 0;
            auto r = resident_->forward_paged_greedy(
                hidden_.data(), seq_lens, past_lens, block_tables, max_blocks_per_seq, ops, linear_rows);
            if (r) {
                paged_kv_on_gpu_ = true;
                executed_ = strategy::Placement::GpuResident;
                if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr())) {
                    hp->record_resident_forward(ops, linear_rows);
                }
                return *r;
            }
            if (any_past) return std::unexpected(r.error()); // the CPU does not have the keys and values of these sequences
        }
    }

    {
    std::size_t prompt_rows = shortest_prompt(seq_lens);
    if (!sequences.empty()) {
        prompt_rows = sequences[0]->prompt_rows;
        for (const ServedSequence* q : sequences) prompt_rows = std::min(prompt_rows, q->prompt_rows);
    }
    const tile::PromptScope prompts(prompt_rows);
    layers_[0].input_norm.forward(mdspan2d<const bf16>(hidden_.data(), total_tok, H), mdspan2d<bf16>(norm_buf_.data(), total_tok, H), planner, pool);
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        auto& layer = layers_[l];
        mdspan2d<bf16>       hidden_2d(hidden_.data(), total_tok, H);
        mdspan2d<bf16>       normed_2d(norm_buf_.data(), total_tok, H);
        mdspan2d<const bf16> normed_c(norm_buf_.data(), total_tok, H);
        mdspan2d<bf16>       delta_2d(delta_buf_.data(), total_tok, H);
        mdspan2d<const bf16> delta_c(delta_buf_.data(), total_tok, H);

        const RotaryEmbedding& layer_rope =
            (rope_local_.has_value() && layer.full_attn.weights().sliding_window > 0) ? *rope_local_ : rope_;
        layer.full_attn.forward_paged(
            normed_c, delta_2d, layer.kv_layer_idx, paged_kv, layer_rope,
            gqa_scratch_, planner, pool, seq_lens, past_lens, block_tables, max_blocks_per_seq);
        if (layer.pre_ffn_norm.valid()) {
            layer.post_attn_norm.forward(delta_c, delta_2d, planner, pool);
            layer.pre_ffn_norm.forward_fused_residual(hidden_2d, delta_c, normed_2d, planner, pool);
        } else {
            layer.post_attn_norm.forward_fused_residual(hidden_2d, delta_c, normed_2d, planner, pool);
        }
        if (layer.is_moe) {
            layer.moe_ffn.forward(normed_c, delta_2d, ffn_scratch_, planner, pool);
        } else {
            layer.dense_ffn.forward(normed_c, delta_2d, ffn_scratch_, planner, pool);
        }
        if (layer.post_ffn_norm.valid()) {
            layer.post_ffn_norm.forward(delta_c, delta_2d, planner, pool);
        }
        if (l + 1 < layers_.size()) layers_[l + 1].input_norm.forward_fused_residual(hidden_2d, delta_c, normed_2d, planner, pool);
        else                        ops::residual_add_bf16(hidden_2d, delta_c, planner, pool);
    }
    }

    if (out.empty()) return next_tokens;
    if (norm_buf_.size() < rows * H) norm_buf_.resize(rows * H);
    for (std::size_t i = 0; i < rows; ++i)
        final_norm_.forward(mdspan2d<const bf16>(hidden_.data() + out[i].row * H, 1, H), mdspan2d<bf16>(norm_buf_.data() + i * H, 1, H), planner, pool);
    }
    if (out.empty()) return next_tokens;
    // Row i produced `tok`. False = the rows of this sequence after it were computed from a wrong guess.
    const auto accept = [&](std::size_t i, std::size_t tok) {
        const auto [b, row] = out[i];
        next_tokens[b] = tok;
        if (sequences.empty() || sequences[b]->guesses == 0) return true;
        sequences[b]->tokens.push_back(tok);
        return i + 1 == rows || out[i + 1].seq != b || tok == tokens_packed[row + 1];
    };
    const auto next_sequence = [&](std::size_t i) {
        const std::size_t b = out[i].seq;
        while (i < rows && out[i].seq == b) ++i;
        return i;
    };

    if (is_greedy) {
        if (!on_device) {
            best.resize(rows);
            lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), rows, H), best, planner, pool);
        }
        for (std::size_t i = 0; i < rows;) i = accept(i, best[i]) ? i + 1 : next_sequence(i);
        return next_tokens;
    }

    if (!on_device) {
        if (logits_scratch_.size() < rows * V) logits_scratch_.resize(rows * V);
        lm_head_.forward_batch_logits(
            mdspan2d<const bf16>(norm_buf_.data(), rows, H),
            mdspan2d<float>(logits_scratch_.data(), rows, V), planner, pool);
        apply_final_softcap(std::span<float>(logits_scratch_.data(), rows * V));
    }
    ServedSequence ahead; // recent tokens of a sequence with guesses, as they will be once the scheduler has taken the tokens
    for (std::size_t i = 0; i < rows;) {
        const std::size_t b = out[i].seq;
        const std::span<const float> logits(logits_scratch_.data() + i * V, V);
        if (!sequences.empty()) {
            ServedSequence& q = *sequences[b];
            const bool guessing = q.guesses > 0;
            if (guessing && (i == 0 || out[i - 1].seq != b)) { ahead.recent = q.recent; ahead.output = q.output; }
            const ServedSequence& now = guessing ? ahead : q;
            const std::size_t tok = lm_head_.sample_from_logits(logits, sampling_of(b), q.rng, now.recent, now.output);
            if (guessing) ahead.produced(tok);
            i = accept(i, tok) ? i + 1 : next_sequence(i);
            continue;
        }
        const std::uint32_t skey = seq_key_for(b);
        next_tokens[b] = lm_head_.sample_from_logits(logits, sampling_of(b), paged_rng_[skey], paged_recent_tokens_[skey], paged_generated_tokens_[skey]);
        auto& gen = paged_generated_tokens_[skey];
        gen.push_back(next_tokens[b]);
        if (gen.size() > 512) gen.erase(gen.begin(), gen.begin() + static_cast<std::ptrdiff_t>(gen.size() - 512));
        ++i;
    }
    return next_tokens;
}

void register_qwen2_model() {
    auto factory = [](const ModelConfig& cfg, SafetensorsArchive&& archive, std::size_t max_seq,
                      WeightFormat runtime_quant, bool pack_b, std::size_t max_batch, ThreadPool* quant_pool)
        -> Result<std::unique_ptr<IModel>> {
        auto m = Qwen2Model::create(cfg, std::move(archive), max_seq, runtime_quant, quant_pool, pack_b, max_batch);
        if (!m) return std::unexpected(m.error());
        return std::unique_ptr<IModel>(std::move(*m));
    };

    auto gguf_factory = [](const ModelConfig& cfg, GgufArchive&& archive, std::size_t max_seq,
                           bool pack_b, std::size_t max_batch, ThreadPool* quant_pool, WeightFormat runtime_quant)
        -> Result<std::unique_ptr<IModel>> {
        auto m = Qwen2Model::create_from_gguf(cfg, std::move(archive), max_seq, pack_b, max_batch, quant_pool, runtime_quant);
        if (!m) return std::unexpected(m.error());
        return std::unique_ptr<IModel>(std::move(*m));
    };

    auto& reg = ModelRegistry::instance();
    const char* types[] = {
        "qwen2", "qwen2.5", "qwen2_moe",
        "qwen2_vl", "qwen2_5_vl",
        "qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_moe",
        "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
        "qwen3_6", "qwen3_6_text", "qwen3_6_moe", "qwen3_6_moe_text",
        "qwen3_8", "qwen3_8_text", "qwen3_8_moe", "qwen3_8_moe_text",
        "llama", "llama3", "llama4", "llama4_text",
        "mistral", "mixtral",
        "gemma", "gemma2", "gemma3", "gemma3_text",
        "phi3", "phi4",
        "deepseek_v2", "deepseek_v3",
    };
    for (const char* t : types) {
        reg.register_model(t, factory, gguf_factory);
    }
}

} // namespace drex

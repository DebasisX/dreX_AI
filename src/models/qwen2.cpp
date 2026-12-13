#include "drex/models/qwen2.hpp"
#include "drex/core/kernels.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/hal/backend.hpp"

#include <algorithm>
#include <string>

namespace drex {

namespace {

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
    auto rg = load_w(lp + "mlp.gate.weight", WeightFormat::Empty);
    if (!rg) return std::unexpected(rg.error());
    mw.router_gate = *rg;

    const std::size_t E = cfg.num_experts;
    mw.experts.reserve(E);

    if (arch.contains(lp + "mlp.experts.gate_up_proj") && arch.contains(lp + "mlp.experts.down_proj")) {
        auto gu = arch.get_bf16_3d(lp + "mlp.experts.gate_up_proj");
        auto dn = arch.get_bf16_3d(lp + "mlp.experts.down_proj");
        if (!gu) return std::unexpected(gu.error());
        if (!dn) return std::unexpected(dn.error());

        const std::size_t inter = gu->extent(1) / 2;
        const std::size_t H     = gu->extent(2);
        const std::size_t gu_stride = 2 * inter * H;
        const std::size_t dn_stride = H * inter;

        for (std::size_t e = 0; e < E; ++e) {
            const bf16* g_ptr = gu->data_handle() + e * gu_stride;
            const bf16* u_ptr = g_ptr + inter * H;
            const bf16* d_ptr = dn->data_handle() + e * dn_stride;
            mw.experts.push_back(SwigluWeights{
                conv_w(QuantLinearWeight(mdspan2d<const bf16>(g_ptr, inter, H))),
                conv_w(QuantLinearWeight(mdspan2d<const bf16>(u_ptr, inter, H))),
                conv_w(QuantLinearWeight(mdspan2d<const bf16>(d_ptr, H, inter)))
            });
        }
    } else {
        for (std::size_t e = 0; e < E; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            auto wg = load_w(ep + "gate_proj.weight", WeightFormat::Empty);
            auto wu = load_w(ep + "up_proj.weight",   WeightFormat::Empty);
            auto wd = load_w(ep + "down_proj.weight", WeightFormat::Empty);
            if (!wg) return std::unexpected(wg.error());
            if (!wu) return std::unexpected(wu.error());
            if (!wd) return std::unexpected(wd.error());
            mw.experts.push_back(SwigluWeights{*wg, *wu, *wd});
        }
    }

    if (arch.contains(lp + "mlp.shared_expert.gate_proj.weight")) {
        mw.has_shared_expert = true;
        auto sg = load_w(lp + "mlp.shared_expert.gate_proj.weight", WeightFormat::Empty);
        auto su = load_w(lp + "mlp.shared_expert.up_proj.weight",   WeightFormat::Empty);
        auto sd = load_w(lp + "mlp.shared_expert.down_proj.weight", WeightFormat::Empty);
        if (!sg) return std::unexpected(sg.error());
        if (!su) return std::unexpected(su.error());
        if (!sd) return std::unexpected(sd.error());
        mw.shared_expert = SwigluWeights{*sg, *su, *sd};
        if (arch.contains(lp + "mlp.shared_expert_gate.weight")) {
            auto sgg = load_w(lp + "mlp.shared_expert_gate.weight", WeightFormat::Empty);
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

    auto load_w = [&](const std::string& key, WeightFormat fmt_override = WeightFormat::Empty,
                      bool allow_pack = true) -> Result<QuantLinearWeight> {
        auto w = QuantLinearWeight::from_safetensors(model->archive_, key);
        if (!w) return std::unexpected(w.error());
        return conv_w(*w, fmt_override, allow_pack);
    };

    const std::string tp = detect_text_prefix(model->archive_);
    const std::size_t eff_max_seq = std::min(max_seq_len, cfg.max_position_embeddings);
    const bool zc = cfg.rms_norm_zero_centered;

    if (cfg.vision.enabled) {
        auto vis = load_vision_encoder(cfg, model->archive_);
        if (!vis) return std::unexpected(vis.error());
        model->vision_ = std::move(*vis);
    }

    // Keep embeddings unwrapped (allow_pack = false) for O(1) row lookup, converted if Q4_0 -> Q8_0
    const WeightFormat emb_q = (runtime_quant == WeightFormat::GGUF_Q4_0) ? WeightFormat::GGUF_Q8_0 : runtime_quant;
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

    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string lp = tp + "layers." + std::to_string(i) + ".";

        auto in_norm   = model->archive_.get_bf16_1d(lp + "input_layernorm.weight");
        auto post_norm = model->archive_.get_bf16_1d(lp + "post_attention_layernorm.weight");
        if (!in_norm)   return std::unexpected(in_norm.error());
        if (!post_norm) return std::unexpected(post_norm.error());

        QwenLayer layer;
        layer.input_norm     = RMSNorm(*in_norm, cfg.rms_norm_eps, zc);
        layer.post_attn_norm = RMSNorm(*post_norm, cfg.rms_norm_eps, zc);
        layer.attn_type      = cfg.layer_type(i);

        if (model->archive_.contains(lp + "linear_attn.out_proj.weight")) {
            layer.attn_type = LayerAttnType::LinearAttention;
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
        } else {
            layer.kv_layer_idx = num_full_attn_layers++;
            auto wq = load_w(lp + "self_attn.q_proj.weight");
            auto wk = load_w(lp + "self_attn.k_proj.weight");
            auto wv = load_w(lp + "self_attn.v_proj.weight");
            auto wo = load_w(lp + "self_attn.o_proj.weight");
            if (!wq) return std::unexpected(wq.error());
            if (!wk) return std::unexpected(wk.error());
            if (!wv) return std::unexpected(wv.error());
            if (!wo) return std::unexpected(wo.error());

            GqaWeights gw;
            gw.wq = *wq;
            gw.wk = *wk;
            gw.wv = *wv;
            gw.wo = *wo;
            gw.has_output_gate = cfg.attn_output_gate ||
                                 (wq->rows == 2 * cfg.num_attention_heads * cfg.head_dim);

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

            layer.full_attn = GqaAttention(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, gw);
        }

        if (cfg.is_moe() && model->archive_.contains(lp + "mlp.gate.weight")) {
            layer.is_moe = true;
            auto mw = load_moe_weights(cfg, model->archive_, lp, load_w, conv_w);
            if (!mw) return std::unexpected(mw.error());
            layer.moe_ffn = MoeFfn(cfg.num_experts_per_tok, cfg.norm_topk_prob, std::move(*mw));
        } else {
            layer.is_moe = false;
            auto w_gate = load_w(lp + "mlp.gate_proj.weight");
            auto w_up   = load_w(lp + "mlp.up_proj.weight");
            auto w_down = load_w(lp + "mlp.down_proj.weight");
            if (!w_gate) return std::unexpected(w_gate.error());
            if (!w_up)   return std::unexpected(w_up.error());
            if (!w_down) return std::unexpected(w_down.error());
            layer.dense_ffn = SwigluFfn(SwigluWeights{*w_gate, *w_up, *w_down});
        }

        model->layers_.push_back(std::move(layer));
    }

    const std::size_t eff_batch = std::max<std::size_t>(1, max_batch_size);
    model->rope_ = RotaryEmbedding(eff_max_seq, cfg.rotary_dim(), cfg.rope_theta,
                                   cfg.has_mrope, cfg.mrope_section);
    const bool defer_kv_numa = (quant_pool && quant_pool->numa_aware());
    model->kv_cache_ = KVCache(std::max<std::size_t>(1, num_full_attn_layers),
                               cfg.num_key_value_heads, eff_max_seq, cfg.head_dim, eff_batch, defer_kv_numa);
    if (defer_kv_numa) model->kv_cache_.numa_first_touch(*quant_pool);
    model->num_dn_layers_ = num_linear_attn_layers;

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

    auto get_lin = [&](const std::string& k1, const std::string& k2 = "", bool allow_pack = true,
                       WeightFormat fmt_override = WeightFormat::Empty) -> Result<QuantLinearWeight> {
        const std::string& k = g.contains(k1) ? k1 : k2;
        if (k.empty() || !g.contains(k)) {
            return fail(ErrorCode::InvalidArgument, "Missing GGUF weight tensor: " + k1);
        }
        auto tv = g.get(k);
        if (!tv) return std::unexpected(tv.error());
        auto qw = QuantLinearWeight::from_gguf(*tv);
        if (!qw) return std::unexpected(qw.error());
        WeightFormat target = (fmt_override != WeightFormat::Empty) ? fmt_override : runtime_quant;
        if (target != WeightFormat::Empty || (allow_pack && pack_b)) {
            return convert_and_pack_weight(
                *qw, target != WeightFormat::Empty ? target : qw->format,
                allow_pack && pack_b, model->quant_arena_, quant_pool);
        }
        return qw;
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
    if (emb_q == WeightFormat::Q8_VNNI4 || emb_q == WeightFormat::GGUF_Q4_0) emb_q = WeightFormat::GGUF_Q8_0;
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
    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string gp = "blk." + std::to_string(i) + ".";
        const std::string hp = "model.layers." + std::to_string(i) + ".";

        auto in_norm   = get_norm(gp + "attn_norm.weight", hp + "input_layernorm.weight");
        auto post_norm = get_norm(gp + "ffn_norm.weight",  hp + "post_attention_layernorm.weight");
        if (!in_norm)   return std::unexpected(in_norm.error());
        if (!post_norm) return std::unexpected(post_norm.error());

        QwenLayer layer;
        layer.input_norm     = *in_norm;
        layer.post_attn_norm = *post_norm;
        layer.attn_type      = LayerAttnType::FullAttention;
        layer.kv_layer_idx   = i;

        auto wq = get_lin(gp + "attn_q.weight",      hp + "self_attn.q_proj.weight");
        auto wk = get_lin(gp + "attn_k.weight",      hp + "self_attn.k_proj.weight");
        auto wv = get_lin(gp + "attn_v.weight",      hp + "self_attn.v_proj.weight");
        auto wo = get_lin(gp + "attn_output.weight", hp + "self_attn.o_proj.weight");
        if (!wq) return std::unexpected(wq.error());
        if (!wk) return std::unexpected(wk.error());
        if (!wv) return std::unexpected(wv.error());
        if (!wo) return std::unexpected(wo.error());

        GqaWeights gw;
        gw.wq = *wq; gw.wk = *wk; gw.wv = *wv; gw.wo = *wo;
        gw.has_output_gate = cfg.attn_output_gate || (wq->rows == 2 * cfg.num_attention_heads * cfg.head_dim);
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
        layer.full_attn = GqaAttention(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, gw);

        auto wg = get_lin(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight");
        auto wu = get_lin(gp + "ffn_up.weight",   hp + "mlp.up_proj.weight");
        auto wd = get_lin(gp + "ffn_down.weight", hp + "mlp.down_proj.weight");
        if (!wg) return std::unexpected(wg.error());
        if (!wu) return std::unexpected(wu.error());
        if (!wd) return std::unexpected(wd.error());
        layer.dense_ffn = SwigluFfn(SwigluWeights{*wg, *wu, *wd});

        model->layers_.push_back(std::move(layer));
    }

    model->rope_ = RotaryEmbedding(eff_max_seq, cfg.rotary_dim(), cfg.rope_theta,
                                   cfg.has_mrope, cfg.mrope_section);
    const bool defer_kv_numa = (quant_pool && quant_pool->numa_aware());
    model->kv_cache_ = KVCache(std::max<std::size_t>(1, cfg.num_hidden_layers),
                               cfg.num_key_value_heads, eff_max_seq, cfg.head_dim,
                               std::max<std::size_t>(1, max_batch_size), defer_kv_numa);
    if (defer_kv_numa) model->kv_cache_.numa_first_touch(*quant_pool);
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

void Qwen2Model::record_recent_token(std::size_t slot, std::size_t tok) {
    if (recent_tokens_.size() <= slot) recent_tokens_.resize(slot + 1);
    auto& v = recent_tokens_[slot];
    v.push_back(tok);
    if (v.size() > 256) v.erase(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() - 256));
}

bool Qwen2Model::ensure_resident_ready(const RuntimePlanner& planner) noexcept {
    if (resident_attempted_) return resident_ != nullptr;
    resident_attempted_ = true;

    if (!planner.hetero_fn() || !planner.hetero_planner_ptr() || layers_.empty()) return false;
    auto* hp  = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
    if ((hp->allowed_mask() & hal::kMaskGPU) == 0) return false;
    auto* gpu = hal::BackendRegistry::instance().best_for_class(hal::DeviceClass::GPU);
    if (!gpu || !gpu->is_available()) return false;

    auto gpu_supports_wt = [](const QuantLinearWeight& W) noexcept {
        if (!W.ptr || W.rows == 0 || W.cols == 0) return false;
        if (W.format == WeightFormat::BF16 || W.format == WeightFormat::GGUF_Q8_0 ||
            W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q5_0) return true;
        if ((W.format == WeightFormat::GGUF_Q4_K || W.format == WeightFormat::GGUF_Q6_K) && (W.cols % 256) == 0) return true;
        return false;
    };

    hal::ModelMemoryFootprint fp;
    fp.hidden_size       = cfg_.hidden_size;
    fp.intermediate_size = cfg_.intermediate_size;
    fp.vocab_size        = cfg_.vocab_size;
    fp.max_seq_len       = kv_cache_.max_seq_len();
    fp.kv_bytes_per_layer =
        2ull * kv_cache_.batch_size() * cfg_.num_key_value_heads * kv_cache_.max_seq_len() * cfg_.head_dim * sizeof(bf16);
    fp.activation_workspace_bytes = 64ull * 1024ull * 1024ull;

    fp.layer_weight_bytes.reserve(layers_.size());
    for (const auto& lay : layers_) {
        if (lay.attn_type != LayerAttnType::FullAttention || lay.is_moe) {
            fp.all_layers_gpu_supported = false;
            break;
        }
        const auto& gw = lay.full_attn.weights();
        const auto& fw = lay.dense_ffn.weights();
        if (gw.has_output_gate ||
            !gpu_supports_wt(gw.wq) || !gpu_supports_wt(gw.wk) || !gpu_supports_wt(gw.wv) || !gpu_supports_wt(gw.wo) ||
            !gpu_supports_wt(fw.w_gate) || !gpu_supports_wt(fw.w_up) || !gpu_supports_wt(fw.w_down)) {
            fp.all_layers_gpu_supported = false;
            break;
        }
        std::size_t lb =
            gw.wq.rows * gw.wq.row_bytes() + gw.wk.rows * gw.wk.row_bytes() +
            gw.wv.rows * gw.wv.row_bytes() + gw.wo.rows * gw.wo.row_bytes() +
            fw.w_gate.rows * fw.w_gate.row_bytes() + fw.w_up.rows * fw.w_up.row_bytes() +
            fw.w_down.rows * fw.w_down.row_bytes();
        fp.layer_weight_bytes.push_back(lb);
    }
    const auto& lmw = lm_head_.weight();
    fp.lm_head_gpu_supported = gpu_supports_wt(lmw);
    fp.lm_head_bytes = lmw.rows * lmw.row_bytes();

    if (!fp.all_layers_gpu_supported || fp.layer_weight_bytes.size() != layers_.size()) {
        return false;
    }

    placement_ = hp->plan_model_placement(fp, gpu->free_memory_bytes());
    if (placement_.gpu_layers == 0) return false;

    hal::ResidentModelDesc desc;
    desc.hidden_size       = cfg_.hidden_size;
    desc.intermediate_size = cfg_.intermediate_size;
    desc.vocab_size        = cfg_.vocab_size;
    desc.num_heads         = cfg_.num_attention_heads;
    desc.num_kv_heads      = cfg_.num_key_value_heads;
    desc.head_dim          = cfg_.head_dim;
    desc.rotary_dim        = rope_.rotary_dim();
    desc.max_seq_len       = rope_.max_seq_len();
    desc.max_batch_size    = kv_cache_.batch_size();
    desc.cos_table         = rope_.cos_ptr();
    desc.sin_table         = rope_.sin_ptr();

    desc.layers.reserve(placement_.gpu_layers);
    for (std::size_t i = 0; i < placement_.gpu_layers; ++i) {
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
        desc.layers.push_back(ld);
    }

    desc.has_lm_head              = placement_.lm_head_on_gpu;
    desc.final_norm_w             = final_norm_.weight_ptr();
    desc.final_norm_eps           = final_norm_.eps();
    desc.final_norm_zero_centered = final_norm_.zero_centered();
    desc.lm_head_w                = lmw;

    auto res = gpu->create_resident_transformer(desc);
    if (!res) {
        placement_ = hal::ModelPlacementPlan{};
        return false;
    }
    resident_ = std::move(*res);
    return true;
}

std::string Qwen2Model::placement_summary(const RuntimePlanner* planner) const {
    if (!resident_) {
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
    } else {
        s = "Tiered (GPU " + std::to_string(placement_.gpu_layers)
          + " -> NPU " + std::to_string(placement_.npu_layers)
          + " -> CPU " + std::to_string(placement_.cpu_layers) + " layers)";
    }
    return s;
}

void Qwen2Model::run_layers(std::size_t seq_len, const RuntimePlanner& planner, ThreadPool& pool,
                            std::span<const std::array<std::size_t, 3>> pos3d) noexcept {
    run_layers_batch(std::span<const std::size_t>(&seq_len, 1), planner, pool, pos3d);
}

void Qwen2Model::run_layers_batch(std::span<const std::size_t> seq_lens, const RuntimePlanner& planner,
                                  ThreadPool& pool, std::span<const std::array<std::size_t, 3>> pos3d) noexcept {
    const std::size_t B = seq_lens.size();
    std::size_t total_seq = 0;
    for (std::size_t s : seq_lens) total_seq += s;

    if (layers_.empty()) {
        for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(seq_lens[b], b);
        return;
    }

    std::size_t start_layer = 0;
    if (pos3d.empty() && ensure_resident_ready(planner) && resident_ && resident_->num_resident_layers() > 0 &&
        resident_->ensure_batch_capacity(B)) {
        std::vector<std::size_t> past_lens(B);
        for (std::size_t b = 0; b < B; ++b) past_lens[b] = kv_cache_.seq_len(b);
        std::uint64_t ops = 0, rows = 0;
        if (resident_->forward_layers(hidden_.data(), hidden_.data(), seq_lens, past_lens, ops, rows)) {
            if (auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr())) {
                hp->record_resident_forward(ops, rows);
            }
            start_layer = resident_->num_resident_layers();
            if (start_layer >= layers_.size()) {
                for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(seq_lens[b], b);
                return;
            }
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

    // First active CPU/NPU layer input norm (subsequent layers fuse input_norm with prior layer residual add!)
    layers_[start_layer].input_norm.forward(hidden_c, normed, planner, pool);

    for (std::size_t l = start_layer; l < layers_.size(); ++l) {
        const auto& layer = layers_[l];

        // 1. Attention: Full GQA (fused QKV) OR Gated DeltaNet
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
        } else {
            if (B == 1) {
                layer.full_attn.forward(normed_c, delta, layer.kv_layer_idx, kv_cache_, rope_,
                                        gqa_scratch_, planner, pool, pos3d);
            } else {
                layer.full_attn.forward_batch(normed_c, delta, layer.kv_layer_idx, kv_cache_, rope_,
                                              gqa_scratch_, planner, pool, seq_lens, pos3d);
            }
        }

        // 2. Fused Residual Add + Post-Attn RMSNorm
        layer.post_attn_norm.forward_fused_residual(hidden, delta_c, normed, planner, pool);

        // 3. MLP: Sparse MoE OR Fused Dense SwiGLU
        if (layer.is_moe) {
            layer.moe_ffn.forward(normed_c, delta, ffn_scratch_, planner, pool);
        } else {
            layer.dense_ffn.forward(normed_c, delta, ffn_scratch_, planner, pool);
        }

        // 4. Inter-Layer Fused Residual Add + Next Layer Input RMSNorm (saves L-1 passes & barriers!)
        if (l + 1 < layers_.size()) {
            layers_[l + 1].input_norm.forward_fused_residual(hidden, delta_c, normed, planner, pool);
        } else {
            ops::residual_add_bf16(hidden, delta_c, planner, pool);
        }
    }

    for (std::size_t b = 0; b < B; ++b) kv_cache_.advance(seq_lens[b], b);
}

Result<std::size_t> Qwen2Model::prefill(
    std::span<const std::size_t> tokens,
    const SamplingParams& sampling,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    if (tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty prompt tokens");
    if (kv_cache_.seq_len() + tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Prompt exceeds KV cache capacity");
    }

    const std::size_t seq = tokens.size();
    const std::size_t H   = cfg_.hidden_size;
    ensure_hidden_scratch(seq);
    if (recent_tokens_.empty()) recent_tokens_.resize(1);
    recent_tokens_[0].clear();
    for (std::size_t t : tokens) record_recent_token(0, t);

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);

    if (ensure_resident_ready(planner) && placement_.mode == hal::PlacementMode::GpuResidentFull) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const std::size_t past = kv_cache_.seq_len();
        std::uint64_t ops = 0, rows = 0;
        if (sampling.temperature <= 1e-6f && sampling.repeat_penalty <= 1.0001f) {
            auto r = resident_->forward_greedy(hidden_.data(), seq, past, ops, rows);
            if (r) {
                kv_cache_.advance(seq);
                if (hp) hp->record_resident_forward(ops, rows);
                rng_.seed(sampling.seed);
                record_recent_token(0, *r);
                return *r;
            }
        } else {
            const std::size_t V = cfg_.vocab_size;
            if (logits_scratch_.size() < V) logits_scratch_.resize(V);
            std::array<std::size_t, 1> sl{seq}, pl{past};
            if (resident_->forward_logits(hidden_.data(), sl, pl, logits_scratch_.data(), ops, rows)) {
                kv_cache_.advance(seq);
                if (hp) hp->record_resident_forward(ops, rows);
                rng_.seed(sampling.seed);
                std::size_t tok = lm_head_.sample_from_logits(
                    std::span<const float>(logits_scratch_.data(), V), sampling, rng_, recent_tokens_[0]);
                record_recent_token(0, tok);
                return tok;
            }
        }
    }

    run_layers(seq, planner, pool);

    mdspan2d<const bf16> last_in_2d(hidden_.data() + (seq - 1) * H, 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, planner, pool);

    rng_.seed(sampling.seed);
    std::size_t tok = lm_head_.sample(std::span<const bf16>(norm_buf_.data(), H),
                                      sampling, rng_, logits_scratch_, planner, pool, recent_tokens_[0]);
    record_recent_token(0, tok);
    return tok;
}

Result<std::vector<std::size_t>> Qwen2Model::prefill_batch(
    std::span<const std::span<const std::size_t>> sequences,
    const SamplingParams& sampling,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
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
    }

    std::size_t off = 0;
    for (std::size_t b = 0; b < B; ++b) {
        embedding_.lookup(sequences[b], mdspan2d<bf16>(hidden_.data() + off * H, seq_lens[b], H));
        off += seq_lens[b];
    }

    if (ensure_resident_ready(planner) && placement_.mode == hal::PlacementMode::GpuResidentFull &&
        resident_->ensure_batch_capacity(B)) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        std::vector<std::size_t> past_lens(B);
        for (std::size_t b = 0; b < B; ++b) past_lens[b] = kv_cache_.seq_len(b);
        std::uint64_t ops = 0, rows = 0;
        if (sampling.temperature <= 1e-6f && sampling.repeat_penalty <= 1.0001f) {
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
                        std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b]);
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
    if (sampling.temperature <= 1e-6f && sampling.repeat_penalty <= 1.0001f) {
        lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), B, H), next_tokens, planner, pool);
        for (std::size_t b = 0; b < B; ++b) record_recent_token(b, next_tokens[b]);
        return next_tokens;
    }

    const std::size_t V = cfg_.vocab_size;
    if (logits_scratch_.size() < B * V) logits_scratch_.resize(B * V);
    lm_head_.forward_batch_logits(mdspan2d<const bf16>(norm_buf_.data(), B, H),
                                  mdspan2d<float>(logits_scratch_.data(), B, V), planner, pool);
    for (std::size_t b = 0; b < B; ++b) {
        next_tokens[b] = lm_head_.sample_from_logits(
            std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b]);
        record_recent_token(b, next_tokens[b]);
    }
    return next_tokens;
}

Result<std::size_t> Qwen2Model::prefill_multimodal(
    std::span<const std::size_t> tokens,
    mdspan2d<const bf16> image_patches,
    std::array<std::size_t, 3> grid_thw,
    const SamplingParams& sampling,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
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

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);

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

    mdspan2d<const bf16> last_in_2d(hidden_.data() + (seq - 1) * H, 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, planner, pool);

    rng_.seed(sampling.seed);
    return lm_head_.sample(std::span<const bf16>(norm_buf_.data(), H),
                           sampling, rng_, logits_scratch_, planner, pool);
}

Result<std::size_t> Qwen2Model::decode_next(
    std::size_t token_id,
    const SamplingParams& sampling,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    if (kv_cache_.seq_len() + 1 > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "KV cache full");
    }

    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(1);
    if (recent_tokens_.empty()) recent_tokens_.resize(1);
    if (recent_tokens_[0].empty() || recent_tokens_[0].back() != token_id) {
        record_recent_token(0, token_id);
    }

    embedding_.lookup_single(token_id, std::span<bf16>(hidden_.data(), H));

    if (ensure_resident_ready(planner) && placement_.mode == hal::PlacementMode::GpuResidentFull) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        const std::size_t past = kv_cache_.seq_len();
        std::uint64_t ops = 0, rows = 0;
        if (sampling.temperature <= 1e-6f && sampling.repeat_penalty <= 1.0001f) {
            auto r = resident_->forward_greedy(hidden_.data(), 1, past, ops, rows);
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
            if (resident_->forward_logits(hidden_.data(), sl, pl, logits_scratch_.data(), ops, rows)) {
                kv_cache_.advance(1);
                if (hp) hp->record_resident_forward(ops, rows);
                std::size_t tok = lm_head_.sample_from_logits(
                    std::span<const float>(logits_scratch_.data(), V), sampling, rng_, recent_tokens_[0]);
                record_recent_token(0, tok);
                return tok;
            }
        }
    }

    run_layers(1, planner, pool);

    mdspan2d<const bf16> last_in_2d(hidden_.data(), 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, planner, pool);

    std::size_t tok = lm_head_.sample(std::span<const bf16>(norm_buf_.data(), H),
                                      sampling, rng_, logits_scratch_, planner, pool, recent_tokens_[0]);
    record_recent_token(0, tok);
    return tok;
}

Result<std::vector<std::size_t>> Qwen2Model::decode_batch(
    std::span<const std::size_t> tokens,
    const SamplingParams& sampling,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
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

    std::vector<std::size_t> ones(B, 1);
    if (ensure_resident_ready(planner) && placement_.mode == hal::PlacementMode::GpuResidentFull &&
        resident_->ensure_batch_capacity(B)) {
        auto* hp = static_cast<hal::HeterogeneousPlanner*>(planner.hetero_planner_ptr());
        std::vector<std::size_t> past_lens(B);
        for (std::size_t b = 0; b < B; ++b) past_lens[b] = kv_cache_.seq_len(b);
        std::uint64_t ops = 0, rows = 0;
        if (sampling.temperature <= 1e-6f && sampling.repeat_penalty <= 1.0001f) {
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
                        std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b]);
                    record_recent_token(b, next_tokens[b]);
                }
                return next_tokens;
            }
        }
    }

    run_layers_batch(ones, planner, pool);

    final_norm_.forward(mdspan2d<const bf16>(hidden_.data(), B, H),
                        mdspan2d<bf16>(norm_buf_.data(), B, H), planner, pool);

    std::vector<std::size_t> next_tokens(B);
    if (sampling.temperature <= 1e-6f && sampling.repeat_penalty <= 1.0001f) {
        lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), B, H), next_tokens, planner, pool);
        for (std::size_t b = 0; b < B; ++b) record_recent_token(b, next_tokens[b]);
        return next_tokens;
    }

    const std::size_t V = cfg_.vocab_size;
    if (logits_scratch_.size() < B * V) logits_scratch_.resize(B * V);
    lm_head_.forward_batch_logits(mdspan2d<const bf16>(norm_buf_.data(), B, H),
                                  mdspan2d<float>(logits_scratch_.data(), B, V), planner, pool);
    for (std::size_t b = 0; b < B; ++b) {
        next_tokens[b] = lm_head_.sample_from_logits(
            std::span<const float>(logits_scratch_.data() + b * V, V), sampling, rng_, recent_tokens_[b]);
        record_recent_token(b, next_tokens[b]);
    }
    return next_tokens;
}

Result<std::vector<std::size_t>> Qwen2Model::forward_verify_batch(
    std::span<const std::size_t> batch_tokens,
    const SamplingParams& sampling,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    if (batch_tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty verify batch");
    if (kv_cache_.seq_len() + batch_tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Verify batch exceeds KV cache capacity");
    }

    const std::size_t M = batch_tokens.size();
    const std::size_t H = cfg_.hidden_size;
    ensure_hidden_scratch(M);

    embedding_.lookup(batch_tokens, mdspan2d<bf16>(hidden_.data(), M, H));
    run_layers(M, planner, pool);

    final_norm_.forward(mdspan2d<const bf16>(hidden_.data(), M, H),
                        mdspan2d<bf16>(norm_buf_.data(), M, H), planner, pool);

    std::vector<std::size_t> preds(M);
    if (sampling.temperature <= 1e-6f) {
        lm_head_.forward_batch_argmax(mdspan2d<const bf16>(norm_buf_.data(), M, H),
                                      preds, planner, pool);
        return preds;
    }

    const std::size_t V = cfg_.vocab_size;
    if (logits_scratch_.size() < M * V) logits_scratch_.resize(M * V);
    lm_head_.forward_batch_logits(mdspan2d<const bf16>(norm_buf_.data(), M, H),
                                  mdspan2d<float>(logits_scratch_.data(), M, V),
                                  planner, pool);
    for (std::size_t m = 0; m < M; ++m) {
        preds[m] = lm_head_.sample_from_logits(
            std::span<const float>(logits_scratch_.data() + m * V, V), sampling, rng_);
    }
    return preds;
}

Result<aligned_vector<float>> Qwen2Model::forward_logits(
    std::span<const std::size_t> tokens,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    if (tokens.empty()) return fail(ErrorCode::InvalidArgument, "Empty tokens");
    if (kv_cache_.seq_len() + tokens.size() > kv_cache_.max_seq_len()) {
        return fail(ErrorCode::InvalidDimension, "Sequence exceeds KV cache capacity");
    }

    const std::size_t seq = tokens.size();
    const std::size_t H   = cfg_.hidden_size;
    ensure_hidden_scratch(seq);

    mdspan2d<bf16> hidden(hidden_.data(), seq, H);
    embedding_.lookup(tokens, hidden);
    if (ensure_resident_ready(planner) && placement_.mode == hal::PlacementMode::GpuResidentFull) {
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
    run_layers(seq, planner, pool);

    mdspan2d<const bf16> last_in_2d(hidden_.data() + (seq - 1) * H, 1, H);
    mdspan2d<bf16>       last_out_2d(norm_buf_.data(), 1, H);
    final_norm_.forward(last_in_2d, last_out_2d, planner, pool);

    aligned_vector<float> logits(cfg_.vocab_size);
    lm_head_.forward_logits(std::span<const bf16>(norm_buf_.data(), H),
                            std::span<float>(logits.data(), logits.size()),
                            planner, pool);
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
    if (resident_) resident_->reset();
    for (auto& st : dn_states_) st.reset();
    for (auto& rt : recent_tokens_) rt.clear();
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
    };
    for (const char* t : types) {
        reg.register_model(t, factory, gguf_factory);
    }
}

} // namespace drex

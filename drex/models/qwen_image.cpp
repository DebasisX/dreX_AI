#include "drex/models/qwen_image.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/hal/backend.hpp"
#include "drex/common/json_lite.hpp"
#include "drex/tuner/quick_profile.hpp"
#include "drex/tuner/strategy_store.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace drex {

Result<QwenImageDiTConfig> QwenImageDiTConfig::from_json_file(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) return fail(ErrorCode::IoError, "Cannot open DiT config.json: " + path.string());
    std::ostringstream oss;
    oss << f.rdbuf();
    auto parsed = json::parse(oss.str());
    if (!parsed || !parsed->is_object()) {
        return fail(ErrorCode::ParseError, "Invalid DiT config.json: " + path.string());
    }

    QwenImageDiTConfig c;
    const auto& r = *parsed;
    if (auto* v = r.get("_class_name"))         c.class_name = v->as_string_or(c.class_name);
    if (auto* v = r.get("patch_size"))          c.patch_size = v->as_size(c.patch_size);
    if (auto* v = r.get("in_channels"))         c.in_channels = v->as_size(c.in_channels);
    if (auto* v = r.get("out_channels"))        c.out_channels = v->as_size(c.out_channels);
    if (auto* v = r.get("num_layers"))          c.num_layers = v->as_size(c.num_layers);
    if (auto* v = r.get("attention_head_dim"))  c.attention_head_dim = v->as_size(c.attention_head_dim);
    if (auto* v = r.get("num_attention_heads")) c.num_attention_heads = v->as_size(c.num_attention_heads);
    if (auto* v = r.get("context_in_dim"))      c.context_in_dim = v->as_size(c.context_in_dim);
    else if (auto* v = r.get("joint_attention_dim")) c.context_in_dim = v->as_size(c.context_in_dim);
    if (auto* v = r.get("mlp_ratio"))           c.mlp_ratio = static_cast<float>(v->as_double(c.mlp_ratio));
    if (auto* v = r.get("eps"))                 c.eps = static_cast<float>(v->as_double(c.eps));
    if (auto* v = r.get("axes_dims_rope"); v && v->is_array() && v->as_array().size() == 3) {
        for (std::size_t i = 0; i < 3; ++i) c.axes_dims_rope[i] = v->as_array()[i].as_size();
    }
    return c;
}

namespace {

const float* opt_bias_st(SafetensorsArchive& arch, const std::string& key) {
    if (!arch.contains(key)) return nullptr;
    auto b = arch.get_f32_1d(key);
    return b ? b->data_handle() : nullptr;
}

const bf16* opt_vec_bf16_st(SafetensorsArchive& arch, const std::string& key, std::size_t* out_len = nullptr) {
    if (!arch.contains(key)) return nullptr;
    auto v = arch.get_bf16_1d(key);
    if (!v) return nullptr;
    if (out_len) *out_len = v->extent(0);
    return v->data_handle();
}

} // namespace

Result<std::unique_ptr<QwenImageDiT>> QwenImageDiT::load(
    const QwenImageDiTConfig& cfg,
    const std::filesystem::path& weights_path,
    bool prefetch,
    WeightFormat runtime_quant,
    bool pack_b,
    ThreadPool* quant_pool)
{
    auto m = std::unique_ptr<QwenImageDiT>(new QwenImageDiT());
    m->cfg_  = cfg;
    m->rope_ = AxialRopeTable(cfg.axes_dims_rope, 10000.0f);

    if (std::filesystem::is_regular_file(weights_path) && weights_path.extension() == ".gguf") {
        auto ga = GgufArchive::open(weights_path, prefetch);
        if (!ga) return std::unexpected(ga.error());
        m->gguf_archive_ = std::move(*ga);
        auto st = m->bind_from_gguf();
        if (!st) return std::unexpected(st.error());
        m->apply_quant_and_pack(runtime_quant, pack_b, quant_pool);
        return m;
    }

    auto sa = SafetensorsArchive::open(weights_path, prefetch);
    if (!sa) return std::unexpected(sa.error());
    m->st_archive_ = std::move(*sa);
    auto st = m->bind_from_safetensors();
    if (!st) return std::unexpected(st.error());
    m->apply_quant_and_pack(runtime_quant, pack_b, quant_pool);
    return m;
}

void QwenImageDiT::apply_quant_and_pack(WeightFormat target_fmt, bool pack_b, ThreadPool* pool) {
    if (target_fmt == WeightFormat::Empty && !pack_b) return;
    auto cp = [&](QuantLinearWeight& w) {
        if (w.valid()) {
            w = convert_and_pack_weight(w, target_fmt, pack_b, quant_arena_, pool);
        }
    };
    cp(img_in_w_);
    cp(txt_in_w_);
    cp(norm_out_mod_w_);
    cp(proj_out_w_);
    for (auto& b : blocks_) {
        cp(b.img_mod_w);
        cp(b.to_q_w); cp(b.to_k_w); cp(b.to_v_w); cp(b.to_out_w);
        cp(b.mlp_gate_w); cp(b.mlp_up_w); cp(b.mlp_down_w);
    }
}

Result<void> QwenImageDiT::bind_from_safetensors() {
    auto& a = st_archive_;
    auto req_lin = [&](const std::string& k) -> Result<QuantLinearWeight> {
        return QuantLinearWeight::from_safetensors(a, k);
    };

    // 1. img_in & txt_in
    auto img_in = req_lin("img_in.weight");
    if (!img_in) return std::unexpected(img_in.error());
    img_in_w_ = *img_in;
    img_in_b_ = opt_bias_st(a, "img_in.bias");

    std::string txt_k = a.contains("txt_in.weight") ? "txt_in" : "txt_in.in_layer";
    auto txt_in = req_lin(txt_k + ".weight");
    if (!txt_in) return std::unexpected(txt_in.error());
    txt_in_w_ = *txt_in;
    txt_in_b_ = opt_bias_st(a, txt_k + ".bias");
    if (a.contains("txt_norm.weight")) {
        auto tn = a.get_bf16_1d("txt_norm.weight");
        if (tn) txt_norm_ = RMSNorm(*tn, cfg_.eps);
    }

    // 2. Timestep embedder
    std::string tp = a.contains("time_text_embed.timestep_embedder.linear_1.weight")
                         ? "time_text_embed.timestep_embedder."
                         : "time_embed.";
    auto t1 = req_lin(tp + "linear_1.weight");
    auto t2 = req_lin(tp + "linear_2.weight");
    if (!t1) return std::unexpected(t1.error());
    if (!t2) return std::unexpected(t2.error());
    TimestepEmbedWeights tw;
    tw.linear_1 = *t1;
    tw.bias_1   = opt_bias_st(a, tp + "linear_1.bias");
    tw.linear_2 = *t2;
    tw.bias_2   = opt_bias_st(a, tp + "linear_2.bias");
    time_embed_ = TimestepEmbedder(tw);

    // 3. Transformer blocks
    blocks_.reserve(cfg_.num_layers);
    for (std::size_t i = 0; i < cfg_.num_layers; ++i) {
        const std::string bp = "transformer_blocks." + std::to_string(i) + ".";
        QwenImageDiTBlock blk;

        std::string im_k = a.contains(bp + "img_mod.1.weight") ? (bp + "img_mod.1") : (bp + "img_mod.linear");
        if (!a.contains(im_k + ".weight") && a.contains(bp + "img_mod.weight")) im_k = bp + "img_mod";
        auto imw = req_lin(im_k + ".weight");
        if (!imw) return std::unexpected(imw.error());
        blk.img_mod_w = *imw;
        blk.img_mod_b = opt_bias_st(a, im_k + ".bias");

        blk.img_norm1_w = opt_vec_bf16_st(a, bp + "img_norm1.weight");
        blk.img_norm2_w = opt_vec_bf16_st(a, bp + "img_norm2.weight");

        // Attention
        auto wq = req_lin(bp + "attn.to_q.weight");
        auto wk = req_lin(bp + "attn.to_k.weight");
        auto wv = req_lin(bp + "attn.to_v.weight");
        std::string out_k = a.contains(bp + "attn.to_out.0.weight") ? (bp + "attn.to_out.0") : (bp + "attn.to_out");
        auto wo = req_lin(out_k + ".weight");
        if (!wq) return std::unexpected(wq.error());
        if (!wk) return std::unexpected(wk.error());
        if (!wv) return std::unexpected(wv.error());
        if (!wo) return std::unexpected(wo.error());

        blk.to_q_w   = *wq; blk.to_q_b   = opt_bias_st(a, bp + "attn.to_q.bias");
        blk.to_k_w   = *wk; blk.to_k_b   = opt_bias_st(a, bp + "attn.to_k.bias");
        blk.to_v_w   = *wv; blk.to_v_b   = opt_bias_st(a, bp + "attn.to_v.bias");
        blk.to_out_w = *wo; blk.to_out_b = opt_bias_st(a, out_k + ".bias");

        if (a.contains(bp + "attn.norm_q.weight")) {
            auto nq = a.get_bf16_1d(bp + "attn.norm_q.weight");
            if (nq) blk.norm_q = RMSNorm(*nq, cfg_.eps);
        }
        if (a.contains(bp + "attn.norm_k.weight")) {
            auto nk = a.get_bf16_1d(bp + "attn.norm_k.weight");
            if (nk) blk.norm_k = RMSNorm(*nk, cfg_.eps);
        }

        // Image / Unified MLP (auto-detect SplitSwiGLU vs FusedSwiGLU vs GELU!)
        if (a.contains(bp + "img_mlp.gate_layer.weight") && a.contains(bp + "img_mlp.proj.weight")) {
            blk.mlp_kind = QwenImageDiTBlock::MlpKind::SplitSwiGLU;
            auto wg = req_lin(bp + "img_mlp.gate_layer.weight");
            auto wu = req_lin(bp + "img_mlp.proj.weight");
            auto wd = req_lin(bp + "img_mlp.out.weight");
            if (!wg || !wu || !wd) return fail(ErrorCode::InvalidArgument, "Incomplete SplitSwiGLU in " + bp);
            blk.mlp_gate_w = *wg; blk.mlp_gate_b = opt_bias_st(a, bp + "img_mlp.gate_layer.bias");
            blk.mlp_up_w   = *wu; blk.mlp_up_b   = opt_bias_st(a, bp + "img_mlp.proj.bias");
            blk.mlp_down_w = *wd; blk.mlp_down_b = opt_bias_st(a, bp + "img_mlp.out.bias");
        } else if (a.contains(bp + "img_mlp.gate_up.weight")) {
            blk.mlp_kind = QwenImageDiTBlock::MlpKind::FusedSwiGLU;
            auto wgu = req_lin(bp + "img_mlp.gate_up.weight");
            auto wd  = req_lin(bp + "img_mlp.out.weight");
            if (!wgu || !wd) return fail(ErrorCode::InvalidArgument, "Incomplete FusedSwiGLU in " + bp);
            blk.mlp_gate_w = *wgu; blk.mlp_gate_b = opt_bias_st(a, bp + "img_mlp.gate_up.bias");
            blk.mlp_down_w = *wd;  blk.mlp_down_b = opt_bias_st(a, bp + "img_mlp.out.bias");
        } else {
            blk.mlp_kind = QwenImageDiTBlock::MlpKind::GELU;
            std::string f1 = a.contains(bp + "img_mlp.net.0.proj.weight") ? (bp + "img_mlp.net.0.proj") : (bp + "img_mlp.fc1");
            std::string f2 = a.contains(bp + "img_mlp.net.2.weight")      ? (bp + "img_mlp.net.2")      : (bp + "img_mlp.fc2");
            auto w1 = req_lin(f1 + ".weight");
            auto w2 = req_lin(f2 + ".weight");
            if (!w1 || !w2) return fail(ErrorCode::InvalidArgument, "Incomplete GELU MLP in " + bp);
            blk.mlp_gate_w = *w1; blk.mlp_gate_b = opt_bias_st(a, f1 + ".bias");
            blk.mlp_down_w = *w2; blk.mlp_down_b = opt_bias_st(a, f2 + ".bias");
        }

        blocks_.push_back(std::move(blk));
    }

    // 4. Exit AdaLN (`norm_out.linear`) + `proj_out`
    std::string no_k = a.contains("norm_out.linear.weight") ? "norm_out.linear" : "norm_out";
    auto nom = req_lin(no_k + ".weight");
    auto po  = req_lin("proj_out.weight");
    if (!nom) return std::unexpected(nom.error());
    if (!po)  return std::unexpected(po.error());
    norm_out_mod_w_ = *nom; norm_out_mod_b_ = opt_bias_st(a, no_k + ".bias");
    proj_out_w_     = *po;  proj_out_b_     = opt_bias_st(a, "proj_out.bias");
    return {};
}

Result<void> QwenImageDiT::bind_from_gguf() {
    auto& g = gguf_archive_;
    auto req_lin = [&](const std::string& k) -> Result<QuantLinearWeight> {
        auto tv = g.get(k);
        if (!tv) return std::unexpected(tv.error());
        return QuantLinearWeight::from_gguf(*tv);
    };
    auto opt_bias = [&](const std::string& k) -> const float* {
        if (!g.contains(k)) return nullptr;
        auto tv = g.get(k);
        if (!tv) return nullptr;
        const std::size_t n = tv->numel();
        if (tv->type == GgmlType::F32) return reinterpret_cast<const float*>(tv->ptr);
        if (tv->type == GgmlType::BF16) {
            aligned_vector<float> conv(n);
            const bf16* s = reinterpret_cast<const bf16*>(tv->ptr);
            for (std::size_t i = 0; i < n; ++i) conv[i] = s[i].to_float();
            const float* p = conv.data();
            aux_f32_.push_back(std::move(conv));
            return p;
        }
        return nullptr;
    };
    auto opt_norm = [&](const std::string& k) -> RMSNorm {
        if (!g.contains(k)) return RMSNorm{};
        auto tv = g.get(k);
        if (!tv) return RMSNorm{};
        const std::size_t n = tv->numel();
        if (tv->type == GgmlType::BF16) {
            return RMSNorm(mdspan1d<const bf16>(reinterpret_cast<const bf16*>(tv->ptr), n), cfg_.eps);
        }
        if (tv->type == GgmlType::F32) {
            aligned_vector<bf16> conv(n);
            const float* s = reinterpret_cast<const float*>(tv->ptr);
            for (std::size_t i = 0; i < n; ++i) conv[i] = bf16::from_float(s[i]);
            const bf16* p = conv.data();
            aux_bf16_.push_back(std::move(conv));
            return RMSNorm(mdspan1d<const bf16>(p, n), cfg_.eps);
        }
        return RMSNorm{};
    };

    auto img_in = req_lin("img_in.weight");
    auto txt_in = req_lin("txt_in.weight");
    if (!img_in) return std::unexpected(img_in.error());
    if (!txt_in) return std::unexpected(txt_in.error());
    img_in_w_ = *img_in; img_in_b_ = opt_bias("img_in.bias");
    txt_in_w_ = *txt_in; txt_in_b_ = opt_bias("txt_in.bias");
    txt_norm_ = opt_norm("txt_norm.weight");

    std::string tp = g.contains("time_text_embed.timestep_embedder.linear_1.weight")
                         ? "time_text_embed.timestep_embedder."
                         : "time_embed.";
    auto t1 = req_lin(tp + "linear_1.weight");
    auto t2 = req_lin(tp + "linear_2.weight");
    if (!t1 || !t2) return fail(ErrorCode::InvalidArgument, "Missing timestep_embedder in GGUF");
    TimestepEmbedWeights tw{*t1, opt_bias(tp + "linear_1.bias"), *t2, opt_bias(tp + "linear_2.bias")};
    time_embed_ = TimestepEmbedder(tw);

    blocks_.reserve(cfg_.num_layers);
    for (std::size_t i = 0; i < cfg_.num_layers; ++i) {
        const std::string bp = "transformer_blocks." + std::to_string(i) + ".";
        QwenImageDiTBlock blk;
        std::string im_k = g.contains(bp + "img_mod.1.weight") ? (bp + "img_mod.1") : (bp + "img_mod");
        auto imw = req_lin(im_k + ".weight");
        auto wq  = req_lin(bp + "attn.to_q.weight");
        auto wk  = req_lin(bp + "attn.to_k.weight");
        auto wv  = req_lin(bp + "attn.to_v.weight");
        std::string ok = g.contains(bp + "attn.to_out.0.weight") ? (bp + "attn.to_out.0") : (bp + "attn.to_out");
        auto wo  = req_lin(ok + ".weight");
        if (!imw || !wq || !wk || !wv || !wo) return fail(ErrorCode::InvalidArgument, "Incomplete GGUF block " + bp);

        blk.img_mod_w = *imw; blk.img_mod_b = opt_bias(im_k + ".bias");
        blk.to_q_w = *wq;     blk.to_q_b = opt_bias(bp + "attn.to_q.bias");
        blk.to_k_w = *wk;     blk.to_k_b = opt_bias(bp + "attn.to_k.bias");
        blk.to_v_w = *wv;     blk.to_v_b = opt_bias(bp + "attn.to_v.bias");
        blk.to_out_w = *wo;   blk.to_out_b = opt_bias(ok + ".bias");
        blk.norm_q = opt_norm(bp + "attn.norm_q.weight");
        blk.norm_k = opt_norm(bp + "attn.norm_k.weight");

        if (g.contains(bp + "img_mlp.gate_layer.weight")) {
            blk.mlp_kind = QwenImageDiTBlock::MlpKind::SplitSwiGLU;
            auto wg = req_lin(bp + "img_mlp.gate_layer.weight");
            auto wu = req_lin(bp + "img_mlp.proj.weight");
            auto wd = req_lin(bp + "img_mlp.out.weight");
            if (!wg || !wu || !wd) return fail(ErrorCode::InvalidArgument, "Incomplete GGUF SplitSwiGLU in " + bp);
            blk.mlp_gate_w = *wg;
            blk.mlp_up_w   = *wu;
            blk.mlp_down_w = *wd;
        } else {
            blk.mlp_kind = QwenImageDiTBlock::MlpKind::FusedSwiGLU;
            auto wgu = req_lin(bp + "img_mlp.gate_up.weight");
            auto wd  = req_lin(bp + "img_mlp.out.weight");
            if (!wgu || !wd) return fail(ErrorCode::InvalidArgument, "Incomplete GGUF FusedSwiGLU in " + bp);
            blk.mlp_gate_w = *wgu;
            blk.mlp_down_w = *wd;
        }
        blocks_.push_back(std::move(blk));
    }

    std::string no_k = g.contains("norm_out.linear.weight") ? "norm_out.linear" : "norm_out";
    auto nom = req_lin(no_k + ".weight");
    auto po  = req_lin("proj_out.weight");
    if (!nom) return std::unexpected(nom.error());
    if (!po)  return std::unexpected(po.error());
    norm_out_mod_w_ = *nom; norm_out_mod_b_ = opt_bias(no_k + ".bias");
    proj_out_w_     = *po;  proj_out_b_     = opt_bias("proj_out.bias");
    return {};
}

void QwenImageDiT::run_mlp(
    mdspan2d<bf16> out,
    mdspan2d<const bf16> x,
    QwenImageDiTBlock::MlpKind kind,
    const QuantLinearWeight& w_gate, const float* b_gate,
    const QuantLinearWeight& w_up,   const float* b_up,
    const QuantLinearWeight& w_down, const float* b_down,
    const RuntimePlanner& planner,
    ThreadPool& pool) const
{
    const std::size_t M = x.extent(0);
    if (kind == QwenImageDiTBlock::MlpKind::SplitSwiGLU) {
        // Fast path: if pure BF16 without bias, use fused L1/L2 tile SwiGLU!
        if (w_gate.format == WeightFormat::BF16 && w_up.format == WeightFormat::BF16 && !b_gate && !b_up) {
            const std::size_t inter = w_gate.rows;
            static thread_local aligned_vector<bf16> mid;
            if (mid.size() < M * inter) mid.resize(M * inter);
            ops::fused_gate_up_swiglu_bf16(
                mdspan2d<bf16>(mid.data(), M, inter), x,
                mdspan2d<const bf16>(reinterpret_cast<const bf16*>(w_gate.ptr), w_gate.rows, w_gate.cols),
                mdspan2d<const bf16>(reinterpret_cast<const bf16*>(w_up.ptr),   w_up.rows,   w_up.cols),
                planner, pool);
            ops::linear_quant_bf16_out(out, mdspan2d<const bf16>(mid.data(), M, inter), w_down, b_down, planner, pool);
            return;
        }
        const std::size_t inter = w_gate.rows;
        static thread_local aligned_vector<float> g_buf, u_buf;
        static thread_local aligned_vector<bf16>  mid;
        if (g_buf.size() < M * inter) g_buf.resize(M * inter);
        if (u_buf.size() < M * inter) u_buf.resize(M * inter);
        if (mid.size()   < M * inter) mid.resize(M * inter);
        ops::linear_quant_f32_out(mdspan2d<float>(g_buf.data(), M, inter), x, w_gate, b_gate, planner, pool);
        ops::linear_quant_f32_out(mdspan2d<float>(u_buf.data(), M, inter), x, w_up,   b_up,   planner, pool);
        for (std::size_t i = 0; i < M * inter; ++i) {
            float g = g_buf[i];
            mid[i] = bf16::from_float((g / (1.0f + simd::fast_exp_scalar(-g))) * u_buf[i]);
        }
        ops::linear_quant_bf16_out(out, mdspan2d<const bf16>(mid.data(), M, inter), w_down, b_down, planner, pool);
    } else if (kind == QwenImageDiTBlock::MlpKind::FusedSwiGLU) {
        const std::size_t inter2 = w_gate.rows;
        const std::size_t inter  = inter2 / 2;
        static thread_local aligned_vector<float> gu_buf;
        static thread_local aligned_vector<bf16>  mid;
        if (gu_buf.size() < M * inter2) gu_buf.resize(M * inter2);
        if (mid.size()    < M * inter)  mid.resize(M * inter);
        ops::linear_quant_f32_out(mdspan2d<float>(gu_buf.data(), M, inter2), x, w_gate, b_gate, planner, pool);
        for (std::size_t m = 0; m < M; ++m) {
            const float* g_row = gu_buf.data() + m * inter2;
            const float* u_row = g_row + inter;
            bf16* dst = mid.data() + m * inter;
            for (std::size_t i = 0; i < inter; ++i) {
                float g = g_row[i];
                dst[i] = bf16::from_float((g / (1.0f + simd::fast_exp_scalar(-g))) * u_row[i]);
            }
        }
        ops::linear_quant_bf16_out(out, mdspan2d<const bf16>(mid.data(), M, inter), w_down, b_down, planner, pool);
    } else {
        const std::size_t inter = w_gate.rows;
        static thread_local aligned_vector<bf16> mid;
        if (mid.size() < M * inter) mid.resize(M * inter);
        mdspan2d<bf16> mid_v(mid.data(), M, inter);
        ops::linear_quant_bf16_out(mid_v, x, w_gate, b_gate, planner, pool);
        ops::gelu_tanh_bf16(mid_v, planner, pool);
        ops::linear_quant_bf16_out(out, mdspan2d<const bf16>(mid.data(), M, inter), w_down, b_down, planner, pool);
    }
}

// ============================================================================
// Build & Lock Prefix KV-Cache at t = 0 (Text + Reference Condition Images)
// Block-causal mask:
//   Block 0: text_embeds [0 .. T_txt) -> bidirectional within [0 .. T_txt)
//   Block r: ref_latent_blocks[r]     -> attends to [0 .. end_of_block_r)
// ============================================================================
void QwenImageDiT::build_prefix_cache(
    mdspan2d<const bf16> text_embeds,
    const std::vector<mdspan2d<const bf16>>& ref_latent_blocks,
    const std::vector<std::pair<std::size_t, std::size_t>>& ref_grids_hw,
    DiTPrefixCache& cache_out,
    const RuntimePlanner& planner,
    ThreadPool& pool) const
{
    const std::size_t D  = cfg_.inner_dim();
    const std::size_t NH = cfg_.num_attention_heads;
    const std::size_t HD = cfg_.attention_head_dim;

    const std::size_t t_len = text_embeds.extent(0);
    std::size_t total_prefix = t_len;
    for (const auto& rb : ref_latent_blocks) total_prefix += rb.extent(0);

    cache_out.init(cfg_.num_layers, total_prefix, D);
    if (total_prefix == 0) return;

    aligned_vector<bf16> hidden(total_prefix * D);
    aligned_vector<bf16> normed(total_prefix * D);
    aligned_vector<bf16> q_buf(total_prefix * D);
    aligned_vector<bf16> attn_out(total_prefix * D);
    aligned_vector<bf16> delta(total_prefix * D);

    // 1. Project text embeddings (+ optional txt_norm) into hidden[0 .. t_len)
    if (t_len > 0) {
        if (txt_norm_.valid()) {
            aligned_vector<bf16> tn_buf(t_len * text_embeds.extent(1));
            txt_norm_.forward(text_embeds, mdspan2d<bf16>(tn_buf.data(), t_len, text_embeds.extent(1)), planner, pool);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(hidden.data(), t_len, D),
                                       mdspan2d<const bf16>(tn_buf.data(), t_len, text_embeds.extent(1)),
                                       txt_in_w_, txt_in_b_, planner, pool);
        } else {
            ops::linear_quant_bf16_out(mdspan2d<bf16>(hidden.data(), t_len, D),
                                       text_embeds, txt_in_w_, txt_in_b_, planner, pool);
        }
    }

    // 2. Project each reference condition image block via img_in & build 3D axial RoPE coords + block_ends
    std::vector<std::array<float, 3>> coords(total_prefix);
    std::vector<std::size_t> token_visible_end(total_prefix);

    for (std::size_t i = 0; i < t_len; ++i) {
        float p = static_cast<float>(i);
        coords[i] = {p, p, p};
        token_visible_end[i] = t_len; // Text block is mutually bidirectional
    }

    std::size_t cursor = t_len;
    for (std::size_t r = 0; r < ref_latent_blocks.size(); ++r) {
        const auto& rb = ref_latent_blocks[r];
        const std::size_t rlen = rb.extent(0);
        ops::linear_quant_bf16_out(
            mdspan2d<bf16>(hidden.data() + cursor * D, rlen, D),
            rb, img_in_w_, img_in_b_, planner, pool);

        const std::size_t gh = ref_grids_hw[r].first;
        const std::size_t gw = ref_grids_hw[r].second;
        const std::size_t blk_end = cursor + rlen;
        const float stream_id = static_cast<float>(t_len + r + 1);

        for (std::size_t idx = 0; idx < rlen; ++idx) {
            float py = static_cast<float>(idx / gw);
            float px = static_cast<float>(idx % gw);
            (void)gh;
            coords[cursor + idx] = {stream_id, py, px};
            token_visible_end[cursor + idx] = blk_end; // Block-causal: sees text + refs 0..r!
        }
        cursor = blk_end;
    }

    const auto rope_freqs = rope_.build(coords);

    // 3. Modulate prefix from t = 0.0f (`causal_condition = true`!)
    aligned_vector<bf16> temb_zero;
    time_embed_.forward(0.0f, temb_zero, planner, pool);
    AdaModParams6 mod;
    const float scale_attn = 1.0f / std::sqrt(static_cast<float>(HD));

    for (std::size_t l = 0; l < blocks_.size(); ++l) {
        const auto& blk = blocks_[l];
        compute_ada_mod6(temb_zero, blk.img_mod_w, blk.img_mod_b, mod, planner, pool);

        modulate_norm_bf16(
            mdspan2d<bf16>(normed.data(), total_prefix, D),
            mdspan2d<const bf16>(hidden.data(), total_prefix, D),
            blk.img_norm1_w, mod.shift1(), mod.scale1(), cfg_.eps, false, planner, pool);

        bf16* k_dst = cache_out.k_layer(l);
        bf16* v_dst = cache_out.v_layer(l);

        ops::linear_quant_bf16_out(mdspan2d<bf16>(q_buf.data(), total_prefix, D),
                                   mdspan2d<const bf16>(normed.data(), total_prefix, D),
                                   blk.to_q_w, blk.to_q_b, planner, pool);
        ops::linear_quant_bf16_out(mdspan2d<bf16>(k_dst, total_prefix, D),
                                   mdspan2d<const bf16>(normed.data(), total_prefix, D),
                                   blk.to_k_w, blk.to_k_b, planner, pool);
        ops::linear_quant_bf16_out(mdspan2d<bf16>(v_dst, total_prefix, D),
                                   mdspan2d<const bf16>(normed.data(), total_prefix, D),
                                   blk.to_v_w, blk.to_v_b, planner, pool);

        // QK-Norm + 3D Axial RoPE
        pool.parallel_for(total_prefix, 1, planner.plan_elementwise(total_prefix, D).num_threads,
            [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    bf16* qt = q_buf.data() + t * D;
                    bf16* kt = k_dst + t * D;
                    if (blk.norm_q.valid()) {
                        for (std::size_t h = 0; h < NH; ++h)
                            blk.norm_q.apply_in_place(std::span<bf16>(qt + h * HD, HD));
                    }
                    if (blk.norm_k.valid()) {
                        for (std::size_t h = 0; h < NH; ++h)
                            blk.norm_k.apply_in_place(std::span<bf16>(kt + h * HD, HD));
                    }
                    const float* cr = rope_freqs.cos_buf.data() + t * rope_freqs.half_dim;
                    const float* sr = rope_freqs.sin_buf.data() + t * rope_freqs.half_dim;
                    AxialRopeTable::apply_token_heads(qt, NH, HD, cr, sr);
                    AxialRopeTable::apply_token_heads(kt, NH, HD, cr, sr);
                }
            });

        // Block-Causal Online-Softmax Flash-Attention over prefix
        pool.parallel_for(NH * total_prefix, 1, planner.plan_attention(NH * total_prefix, total_prefix).num_threads,
            [&](std::size_t w0, std::size_t w1, std::size_t) {
                aligned_vector<float> q_f32(HD), acc(HD);
                for (std::size_t wi = w0; wi < w1; ++wi) {
                    std::size_t h  = wi / total_prefix;
                    std::size_t qi = wi % total_prefix;
                    std::size_t kv_end = token_visible_end[qi];

                    simd::bf16_to_f32_row(q_buf.data() + qi * D + h * HD, q_f32.data(), HD);
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    float m_max = -std::numeric_limits<float>::max();
                    float l_sum = 0.0f;

                    for (std::size_t t = 0; t < kv_end; ++t) {
                        const bf16* kt = k_dst + t * D + h * HD;
                        const bf16* vt = v_dst + t * D + h * HD;
                        float s = ops::dot_f32_bf16(q_f32.data(), kt, HD) * scale_attn;
                        float m_new = std::max(m_max, s);
                        float resc  = (l_sum > 0.0f) ? simd::fast_exp_scalar(m_max - m_new) : 0.0f;
                        float p     = simd::fast_exp_scalar(s - m_new);
                        l_sum = l_sum * resc + p;
                        ops::axpy_rescale_f32_bf16(acc.data(), resc, p, vt, HD);
                        m_max = m_new;
                    }
                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (std::size_t d = 0; d < HD; ++d) acc[d] *= inv_l;
                    simd::f32_to_bf16_row(acc.data(), attn_out.data() + qi * D + h * HD, HD);
                }
            });

        // Output proj + Gated Residual 1
        ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), total_prefix, D),
                                   mdspan2d<const bf16>(attn_out.data(), total_prefix, D),
                                   blk.to_out_w, blk.to_out_b, planner, pool);
        gated_residual_add_bf16(mdspan2d<bf16>(hidden.data(), total_prefix, D),
                                mdspan2d<const bf16>(delta.data(), total_prefix, D),
                                mod.gate1(), planner, pool);

        // Modulated Norm 2 + MLP + Gated Residual 2 (skip on final layer since only K/V cache is needed!)
        if (l + 1 < blocks_.size()) {
            modulate_norm_bf16(
                mdspan2d<bf16>(normed.data(), total_prefix, D),
                mdspan2d<const bf16>(hidden.data(), total_prefix, D),
                blk.img_norm2_w, mod.shift2(), mod.scale2(), cfg_.eps, false, planner, pool);

            run_mlp(mdspan2d<bf16>(delta.data(), total_prefix, D),
                    mdspan2d<const bf16>(normed.data(), total_prefix, D),
                    blk.mlp_kind, blk.mlp_gate_w, blk.mlp_gate_b,
                    blk.mlp_up_w, blk.mlp_up_b, blk.mlp_down_w, blk.mlp_down_b,
                    planner, pool);

            gated_residual_add_bf16(mdspan2d<bf16>(hidden.data(), total_prefix, D),
                                    mdspan2d<const bf16>(delta.data(), total_prefix, D),
                                    mod.gate2(), planner, pool);
        }
    }
}

// ============================================================================
// Denoise Target Image Tokens ONLY (Reuses Prefix KV-Cache across all steps!)
// ============================================================================
void QwenImageDiT::forward_denoise(
    mdspan2d<bf16> velocity_out,
    mdspan2d<const bf16> noisy_latents,
    std::size_t grid_h,
    std::size_t grid_w,
    std::size_t target_stream_id,
    float timestep,
    const DiTPrefixCache& prefix_cache,
    const RuntimePlanner& planner,
    ThreadPool& pool) const
{
    forward_denoise_batch(velocity_out, noisy_latents, 1, grid_h, grid_w,
                          target_stream_id, timestep, prefix_cache, planner, pool);
}

void QwenImageDiT::forward_denoise_batch(
    mdspan2d<bf16> velocity_out,
    mdspan2d<const bf16> noisy_latents,
    std::size_t batch_size,
    std::size_t grid_h,
    std::size_t grid_w,
    std::size_t target_stream_id,
    float timestep,
    const DiTPrefixCache& prefix_cache,
    const RuntimePlanner& planner,
    ThreadPool& pool) const
{
    const std::size_t B      = std::max<std::size_t>(1, batch_size);
    const std::size_t N_per  = grid_h * grid_w;
    const std::size_t N_img  = noisy_latents.extent(0); // B * N_per
    const std::size_t P_len  = prefix_cache.prefix_len;
    const std::size_t D      = cfg_.inner_dim();
    const std::size_t NH     = cfg_.num_attention_heads;
    const std::size_t HD     = cfg_.attention_head_dim;
    const float scale_attn   = 1.0f / std::sqrt(static_cast<float>(HD));

    if (scratch_.hidden.size()   < N_img * D) scratch_.hidden.resize(N_img * D);
    if (scratch_.normed.size()   < N_img * D) scratch_.normed.resize(N_img * D);
    if (scratch_.q_img.size()    < N_img * D) scratch_.q_img.resize(N_img * D);
    if (scratch_.k_img.size()    < N_img * D) scratch_.k_img.resize(N_img * D);
    if (scratch_.v_img.size()    < N_img * D) scratch_.v_img.resize(N_img * D);
    if (scratch_.attn_out.size() < N_img * D) scratch_.attn_out.resize(N_img * D);
    if (scratch_.delta.size()    < N_img * D) scratch_.delta.resize(N_img * D);

    bf16* hidden_ptr   = scratch_.hidden.data();
    bf16* normed_ptr   = scratch_.normed.data();
    bf16* q_img_ptr    = scratch_.q_img.data();
    bf16* k_img_ptr    = scratch_.k_img.data();
    bf16* v_img_ptr    = scratch_.v_img.data();
    bf16* attn_out_ptr = scratch_.attn_out.data();
    bf16* delta_ptr    = scratch_.delta.data();

    // 1. Project batched noisy target image patches via img_in (`M = B * N_per`)
    ops::linear_quant_bf16_out(mdspan2d<bf16>(hidden_ptr, N_img, D),
                               noisy_latents, img_in_w_, img_in_b_, planner, pool);

    // 2. Build 3D Axial RoPE frequencies for target image grid (grid_h x grid_w) repeated for each batch item
    std::vector<std::array<float, 3>> img_coords(N_per);
    const float sid = static_cast<float>(target_stream_id);
    for (std::size_t i = 0; i < N_per; ++i) {
        img_coords[i] = {sid, static_cast<float>(i / grid_w), static_cast<float>(i % grid_w)};
    }
    const auto rope_freqs = rope_.build(img_coords);

    // 3. Compute dynamic timestep embedding temb(timestep)
    aligned_vector<bf16> temb;
    time_embed_.forward(timestep, temb, planner, pool);
    AdaModParams6 mod;

    // 4. Run DiT layers across `M = B * N_per` tokens (attending within each batch item + shared prefix KV!)
    for (std::size_t l = 0; l < blocks_.size(); ++l) {
        const auto& blk = blocks_[l];
        compute_ada_mod6(temb, blk.img_mod_w, blk.img_mod_b, mod, planner, pool);

        modulate_norm_bf16(
            mdspan2d<bf16>(normed_ptr, N_img, D),
            mdspan2d<const bf16>(hidden_ptr, N_img, D),
            blk.img_norm1_w, mod.shift1(), mod.scale1(), cfg_.eps, false, planner, pool);

        ops::fused_qkv_quant_bf16_out(
            mdspan2d<bf16>(q_img_ptr, N_img, D),
            mdspan2d<bf16>(k_img_ptr, N_img, D),
            mdspan2d<bf16>(v_img_ptr, N_img, D),
            mdspan2d<const bf16>(normed_ptr, N_img, D),
            blk.to_q_w, blk.to_q_b,
            blk.to_k_w, blk.to_k_b,
            blk.to_v_w, blk.to_v_b,
            planner, pool);

        pool.parallel_for(N_img, 1, planner.plan_elementwise(N_img, D).num_threads,
            [&](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    const std::size_t local_t = t % N_per;
                    bf16* qt = q_img_ptr + t * D;
                    bf16* kt = k_img_ptr + t * D;
                    if (blk.norm_q.valid()) {
                        for (std::size_t h = 0; h < NH; ++h)
                            blk.norm_q.apply_in_place(std::span<bf16>(qt + h * HD, HD));
                    }
                    if (blk.norm_k.valid()) {
                        for (std::size_t h = 0; h < NH; ++h)
                            blk.norm_k.apply_in_place(std::span<bf16>(kt + h * HD, HD));
                    }
                    const float* cr = rope_freqs.cos_buf.data() + local_t * rope_freqs.half_dim;
                    const float* sr = rope_freqs.sin_buf.data() + local_t * rope_freqs.half_dim;
                    AxialRopeTable::apply_token_heads(qt, NH, HD, cr, sr);
                    AxialRopeTable::apply_token_heads(kt, NH, HD, cr, sr);
                }
            });

        const bf16* k_pref = P_len > 0 ? prefix_cache.k_layer(l) : nullptr;
        const bf16* v_pref = P_len > 0 ? prefix_cache.v_layer(l) : nullptr;

        // Online-Softmax Flash-Attention per batch item over [Prefix Cache (P_len) + Item Image (N_per)]!
        pool.parallel_for(NH * N_img, 1, planner.plan_attention(NH * N_img, P_len + N_per).num_threads,
            [&](std::size_t w0, std::size_t w1, std::size_t) {
                aligned_vector<float> q_f32(HD), acc(HD);

                for (std::size_t wi = w0; wi < w1; ++wi) {
                    std::size_t h  = wi / N_img;
                    std::size_t qi = wi % N_img;
                    std::size_t b_idx = qi / N_per;
                    std::size_t img_base = b_idx * N_per;
                    (void)B;
                    simd::bf16_to_f32_row(q_img_ptr + qi * D + h * HD, q_f32.data(), HD);

                    std::fill(acc.begin(), acc.end(), 0.0f);
                    float m_max = -std::numeric_limits<float>::max();
                    float l_sum = 0.0f;

                    for (std::size_t t = 0; t < P_len; ++t) {
                        const bf16* kt = k_pref + t * D + h * HD;
                        const bf16* vt = v_pref + t * D + h * HD;
                        float s = ops::dot_f32_bf16(q_f32.data(), kt, HD) * scale_attn;
                        float m_new = std::max(m_max, s);
                        float resc  = (l_sum > 0.0f) ? simd::fast_exp_scalar(m_max - m_new) : 0.0f;
                        float p     = simd::fast_exp_scalar(s - m_new);
                        l_sum = l_sum * resc + p;
                        ops::axpy_rescale_f32_bf16(acc.data(), resc, p, vt, HD);
                        m_max = m_new;
                    }

                    for (std::size_t t = 0; t < N_per; ++t) {
                        const std::size_t gt = img_base + t;
                        const bf16* kt = k_img_ptr + gt * D + h * HD;
                        const bf16* vt = v_img_ptr + gt * D + h * HD;
                        float s = ops::dot_f32_bf16(q_f32.data(), kt, HD) * scale_attn;
                        float m_new = std::max(m_max, s);
                        float resc  = (l_sum > 0.0f) ? simd::fast_exp_scalar(m_max - m_new) : 0.0f;
                        float p     = simd::fast_exp_scalar(s - m_new);
                        l_sum = l_sum * resc + p;
                        ops::axpy_rescale_f32_bf16(acc.data(), resc, p, vt, HD);
                        m_max = m_new;
                    }

                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    for (std::size_t d = 0; d < HD; ++d) acc[d] *= inv_l;
                    simd::f32_to_bf16_row(acc.data(), attn_out_ptr + qi * D + h * HD, HD);
                }
            });

        // Output proj + Gated Residual 1
        ops::linear_quant_bf16_out(mdspan2d<bf16>(delta_ptr, N_img, D),
                                   mdspan2d<const bf16>(attn_out_ptr, N_img, D),
                                   blk.to_out_w, blk.to_out_b, planner, pool);
        gated_residual_add_bf16(mdspan2d<bf16>(hidden_ptr, N_img, D),
                                mdspan2d<const bf16>(delta_ptr, N_img, D),
                                mod.gate1(), planner, pool);

        // Modulated Norm 2 + MLP + Gated Residual 2
        modulate_norm_bf16(
            mdspan2d<bf16>(normed_ptr, N_img, D),
            mdspan2d<const bf16>(hidden_ptr, N_img, D),
            blk.img_norm2_w, mod.shift2(), mod.scale2(), cfg_.eps, false, planner, pool);

        run_mlp(mdspan2d<bf16>(delta_ptr, N_img, D),
                mdspan2d<const bf16>(normed_ptr, N_img, D),
                blk.mlp_kind, blk.mlp_gate_w, blk.mlp_gate_b,
                blk.mlp_up_w, blk.mlp_up_b, blk.mlp_down_w, blk.mlp_down_b,
                planner, pool);

        gated_residual_add_bf16(mdspan2d<bf16>(hidden_ptr, N_img, D),
                                mdspan2d<const bf16>(delta_ptr, N_img, D),
                                mod.gate2(), planner, pool);
    }

    // 5. Final AdaLNContinuous + `proj_out` -> velocity
    aligned_vector<bf16> silu_t(temb.size());
    for (std::size_t i = 0; i < temb.size(); ++i) {
        float x = temb[i].to_float();
        silu_t[i] = bf16::from_float(x / (1.0f + simd::fast_exp_scalar(-x)));
    }
    aligned_vector<float> out_mod(2 * D);
    ops::linear_quant_f32_out(
        mdspan2d<float>(out_mod.data(), 1, 2 * D),
        mdspan2d<const bf16>(silu_t.data(), 1, silu_t.size()),
        norm_out_mod_w_, norm_out_mod_b_, planner, pool);

    const float* out_scale = out_mod.data();
    const float* out_shift = out_mod.data() + D;
    modulate_norm_bf16(
        mdspan2d<bf16>(normed_ptr, N_img, D),
        mdspan2d<const bf16>(hidden_ptr, N_img, D),
        nullptr, out_shift, out_scale, cfg_.eps, false, planner, pool);

    ops::linear_quant_bf16_out(
        velocity_out,
        mdspan2d<const bf16>(normed_ptr, N_img, D),
        proj_out_w_, proj_out_b_, planner, pool);
}

// ============================================================================
// QwenImagePipeline Implementation
// ============================================================================
QwenImagePipeline::QwenImagePipeline(const RuntimeOptions& opts) : opts_(opts) {
    register_qwen2_model();
    HardwareProfile hw;
    if (!opts.hw_profile_path.empty() && std::filesystem::exists(opts.hw_profile_path)) {
        auto loaded = HardwareProfile::load_json(opts.hw_profile_path);
        hw = loaded ? std::move(*loaded) : HardwareProfile::probe_live();
    } else {
        hw = HardwareProfile::probe_live();
    }
    if (!opts_.enable_hetero) opts_.hw_mask = hal::kMaskCPU;
    opts_.hw_mask &= hal::kMaskAll;
    if (opts_.hw_mask == 0) opts_.hw_mask = hal::kMaskCPU;
    if (opts_.hw_mask != hal::kMaskCPU && hw.accelerators.empty())
        (void)tuner::complete_profile(hw, opts_.hw_mask, opts_.tuning.cache_dir.empty() ? strategy::StrategyStore::default_root() : opts_.tuning.cache_dir, true);

    planner_ = std::make_unique<RuntimePlanner>(hw);
    pool_    = std::make_unique<ThreadPool>(planner_->hw());

    if (opts_.hw_mask != hal::kMaskCPU && !hw.accelerators.empty()) {
        auto& reg = hal::BackendRegistry::instance();
        reg.discover_all();
        int best_gpu_tier = -1;
        double best_gpu_score = -1.0;
        hal::BackendKind best_gpu_kind = hal::BackendKind::OpenCL;
        std::uint32_t best_gpu_index = 0;
        bool found_gpu = false;
        for (const auto& ap : hw.accelerators) {
            if (!ap.caps.available || ap.caps.device_class != hal::DeviceClass::GPU) continue;
            if (!reg.get(ap.caps.backend)) continue;
            int tier = hal::gpu_backend_tier(ap.caps);
            double score = ap.peak_fp16_gflops + ap.mem_bw_gbps * 10.0;
            if (!found_gpu || tier > best_gpu_tier || (tier == best_gpu_tier && score > best_gpu_score)) {
                best_gpu_tier  = tier;
                best_gpu_score = score;
                best_gpu_kind  = ap.caps.backend;
                best_gpu_index = ap.caps.device_index;
                found_gpu      = true;
            }
        }

        hetero_planner_ = std::make_unique<hal::HeterogeneousPlanner>(hw);
        if (found_gpu) hetero_planner_->pin_gpu(best_gpu_kind, best_gpu_index);
        hetero_planner_->set_allowed_mask(opts_.hw_mask);
        if (hetero_planner_->gpu_allowed() || hetero_planner_->npu_allowed()) {
            if (!hal::is_cpu_packed_format(opts_.runtime_quant)) {
                opts_.pack_b = false;
            }
            shard_cache_ = std::make_unique<hal::WeightShardCache>();
            hetero_ctx_.planner = hetero_planner_.get();
            hetero_ctx_.cache   = shard_cache_.get();
            planner_->set_hetero_planner_ptr(hetero_planner_.get());
            planner_->set_hetero_hook(
                &hetero_ctx_,
                [](void* vctx, void* vc, void* va, const void* vw, const float* bias,
                   const RuntimePlanner& pl, void* vpool) {
                    auto* ctx = static_cast<HeteroHookCtx*>(vctx);
                    auto* C   = static_cast<mdspan2d<bf16>*>(vc);
                    auto* A   = static_cast<mdspan2d<const bf16>*>(va);
                    auto* W   = static_cast<const QuantLinearWeight*>(vw);
                    auto* p   = static_cast<ThreadPool*>(vpool);
                    hal::MultiDeviceDispatcher::execute_linear_bf16_out(
                        *C, *A, *W, bias, pl, *p, ctx->planner, nullptr, nullptr, nullptr, ctx->cache);
                });

            if (hetero_planner_->gpu_allowed()) {
                planner_->set_flash_gqa_hook(
                    &hetero_ctx_,
                    [](void* vctx, void* vout, const void* vq, const void* vk, const void* vv,
                       std::size_t seq_q, std::size_t past_len, std::size_t max_seq,
                       std::size_t num_heads, std::size_t num_kv_heads, std::size_t head_dim) -> bool {
                        if (head_dim > 256 || seq_q == 0 || num_heads == 0 || num_kv_heads == 0) return false;
                        auto* ctx = static_cast<HeteroHookCtx*>(vctx);
                        if (!ctx || !ctx->planner || !ctx->planner->gpu_allowed()) return false;
                        auto* gpu = hal::selected_backend(*ctx->planner, hal::DeviceClass::GPU);
                        if (!gpu || !gpu->is_available()) return false;

                        hal::FlashGqaDesc fd;
                        fd.Out          = static_cast<bf16*>(vout);
                        fd.Q            = static_cast<const bf16*>(vq);
                        fd.K_cache      = static_cast<const bf16*>(vk);
                        fd.V_cache      = static_cast<const bf16*>(vv);
                        fd.seq_q        = seq_q;
                        fd.past_len     = past_len;
                        fd.max_seq      = max_seq;
                        fd.num_heads    = num_heads;
                        fd.num_kv_heads = num_kv_heads;
                        fd.head_dim     = head_dim;
                        return static_cast<bool>(gpu->execute_flash_gqa(fd));
                    });
            }
        }
    }
}

Status QwenImagePipeline::load_pipeline(const std::filesystem::path& root_dir) {
    namespace fs = std::filesystem;

    // Locate transformer directory or .gguf file
    fs::path dit_dir = root_dir / "transformer";
    fs::path dit_cfg_path = dit_dir / "config.json";
    if (!fs::exists(dit_cfg_path) && fs::exists(root_dir / "config.json")) {
        dit_dir = root_dir;
        dit_cfg_path = root_dir / "config.json";
    }
    auto dcfg = QwenImageDiTConfig::from_json_file(dit_cfg_path);
    if (!dcfg) return std::unexpected(dcfg.error());

    // Check if there is a .gguf file in transformer/ or root_dir
    fs::path dit_weights = dit_dir;
    bool found_gguf = false;
    for (const auto& dir_cand : {dit_dir, root_dir}) {
        if (!fs::is_directory(dir_cand)) continue;
        for (const auto& entry : fs::directory_iterator(dir_cand)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                dit_weights = entry.path();
                found_gguf = true;
                break;
            }
        }
        if (found_gguf) break;
    }

    // Parse VAE config.json
    fs::path vae_dir = root_dir / "vae";
    VaeConfig vcfg;
    if (fs::exists(vae_dir / "config.json")) {
        std::ifstream vf(vae_dir / "config.json");
        std::ostringstream vss;
        vss << vf.rdbuf();
        if (auto vp = json::parse(vss.str()); vp && vp->is_object()) {
            if (auto* v = vp->get("in_channels"))    vcfg.in_channels = v->as_size(vcfg.in_channels);
            if (auto* v = vp->get("out_channels"))   vcfg.out_channels = v->as_size(vcfg.out_channels);
            if (auto* v = vp->get("z_dim"))          vcfg.z_dim = v->as_size(vcfg.z_dim);
            else if (auto* v = vp->get("latent_channels")) vcfg.z_dim = v->as_size(vcfg.z_dim);
            if (auto* v = vp->get("base_dim"))       vcfg.base_dim = v->as_size(vcfg.base_dim);
            if (auto* v = vp->get("num_res_blocks")) vcfg.num_res_blocks = v->as_size(vcfg.num_res_blocks);
            if (auto* v = vp->get("scaling_factor")) vcfg.scaling_factor = static_cast<float>(v->as_double(1.0));
            if (auto* v = vp->get("shift_factor"))   vcfg.shift_factor = static_cast<float>(v->as_double(0.0));
            if (auto* v = vp->get("dim_mult"); v && v->is_array()) {
                vcfg.dim_mult.clear();
                for (const auto& e : v->as_array()) vcfg.dim_mult.push_back(e.as_size());
            }
            if (auto* v = vp->get("latents_mean"); v && v->is_array()) {
                for (const auto& e : v->as_array()) vcfg.latents_mean.push_back(static_cast<float>(e.as_double()));
            }
            if (auto* v = vp->get("latents_std"); v && v->is_array()) {
                for (const auto& e : v->as_array()) vcfg.latents_std.push_back(static_cast<float>(e.as_double()));
            }
        }
    }

    fs::path te_dir = fs::exists(root_dir / "text_encoder") ? (root_dir / "text_encoder") : fs::path{};
    return load_components(*dcfg, dit_weights, vcfg, vae_dir, te_dir);
}

Status QwenImagePipeline::load_components(
    const QwenImageDiTConfig& dit_cfg,
    const std::filesystem::path& dit_weights_path,
    const VaeConfig& vae_cfg,
    const std::filesystem::path& vae_weights_path,
    const std::filesystem::path& text_encoder_dir)
{
    if (shard_cache_) shard_cache_->clear();
    WeightFormat eff_q = (opts_.runtime_quant != WeightFormat::Empty)
        ? opts_.runtime_quant
        : default_compiled_weight_format();
    auto dit = QwenImageDiT::load(dit_cfg, dit_weights_path, opts_.prefetch_mmap,
                                  eff_q, opts_.pack_b, pool_.get());
    if (!dit) return std::unexpected(dit.error());
    dit_ = std::move(*dit);

    auto vae_arch = SafetensorsArchive::open(vae_weights_path, opts_.prefetch_mmap);
    if (!vae_arch) return std::unexpected(vae_arch.error());
    auto vae = QwenImageVae::load(vae_cfg, std::move(*vae_arch));
    if (!vae) return std::unexpected(vae.error());
    vae_ = std::move(*vae);

    if (!text_encoder_dir.empty()) {
        if (std::filesystem::is_regular_file(text_encoder_dir) && text_encoder_dir.extension() == ".gguf") {
            auto garch = GgufArchive::open(text_encoder_dir, opts_.prefetch_mmap);
            if (!garch) return std::unexpected(garch.error());
            auto tcfg = ModelConfig::from_gguf(*garch);
            if (!tcfg) return std::unexpected(tcfg.error());
            auto tm = ModelRegistry::instance().create_from_gguf(
                *tcfg, std::move(*garch), opts_.max_seq_len, opts_.pack_b, 1, pool_.get(), opts_.runtime_quant);
            if (!tm) return std::unexpected(tm.error());
            text_encoder_ = std::move(*tm);
        } else if (std::filesystem::exists(text_encoder_dir / "config.json")) {
            auto tcfg = ModelConfig::from_json_file(text_encoder_dir / "config.json");
            if (!tcfg) return std::unexpected(tcfg.error());
            auto tarch = SafetensorsArchive::open(text_encoder_dir, opts_.prefetch_mmap);
            if (!tarch) return std::unexpected(tarch.error());
            auto tm = ModelRegistry::instance().create(
                *tcfg, std::move(*tarch), opts_.max_seq_len, eff_q, pool_.get(), opts_.pack_b, 1);
            if (!tm) return std::unexpected(tm.error());
            text_encoder_ = std::move(*tm);
        }
    }

    return {};
}

Result<aligned_vector<bf16>> QwenImagePipeline::encode_prompt(
    std::span<const std::size_t> tokens,
    const std::vector<ImageBuffer>& ref_images)
{
    if (!text_encoder_) {
        return fail(ErrorCode::NotInitialized, "No text_encoder loaded and no prompt_embeds_override provided");
    }
    // If VLM has vision enabled and reference images are present (OmniEdit), extract ViT patches too!
    const auto& tcfg = text_encoder_->config();
    if (tcfg.vision.enabled && !ref_images.empty()) {
        const auto& img = ref_images[0];
        const std::size_t ps = tcfg.vision.patch_size;
        const std::size_t tp = tcfg.vision.temporal_patch_size;
        const std::size_t ic = tcfg.vision.in_channels;
        const std::size_t gh = std::max<std::size_t>(2, (img.height / ps / 2) * 2);
        const std::size_t gw = std::max<std::size_t>(2, (img.width  / ps / 2) * 2);
        ImageBuffer resized = img.resize(gh * ps, gw * ps);

        const std::size_t num_patches = gh * gw;
        const std::size_t pvol = ic * tp * ps * ps;
        aligned_vector<bf16> patches(num_patches * pvol);
        for (std::size_t py = 0; py < gh; ++py) {
            for (std::size_t px = 0; px < gw; ++px) {
                bf16* dst = patches.data() + (py * gw + px) * pvol;
                std::size_t idx = 0;
                for (std::size_t c = 0; c < ic; ++c) {
                    const float* ch_p = resized.data.data() + std::min(c, resized.channels - 1) * resized.height * resized.width;
                    for (std::size_t t = 0; t < tp; ++t) {
                        for (std::size_t y = 0; y < ps; ++y) {
                            for (std::size_t x = 0; x < ps; ++x) {
                                dst[idx++] = bf16::from_float(ch_p[(py * ps + y) * resized.width + (px * ps + x)]);
                            }
                        }
                    }
                }
            }
        }
        return text_encoder_->encode_hidden_states(
            tokens, mdspan2d<const bf16>(patches.data(), num_patches, pvol),
            {1, gh, gw}, *planner_, *pool_);
    }

    return text_encoder_->encode_hidden_states(tokens, {}, {0, 0, 0}, *planner_, *pool_);
}

Result<ImageBuffer> QwenImagePipeline::generate(const ImageGenRequest& req, ImageGenStats* stats_out) {
    ImageGenRequest single = req;
    single.batch_size = 1;
    auto imgs = generate_batch(single, stats_out);
    if (!imgs) return std::unexpected(imgs.error());
    return std::move((*imgs)[0]);
}

Result<std::vector<ImageBuffer>> QwenImagePipeline::generate_batch(
    const ImageGenRequest& req, ImageGenStats* stats_out)
{
    if (!dit_ || !vae_.valid()) {
        return fail(ErrorCode::NotInitialized, "QwenImagePipeline not initialized");
    }
    using clock = std::chrono::steady_clock;
    ImageGenStats stats{};

    const std::size_t B        = std::max<std::size_t>(1, req.batch_size);
    const std::size_t cdim     = dit_->config().context_in_dim;
    const std::size_t pack     = dit_->config().vae_pack_size * dit_->config().patch_size;
    const std::size_t vae_ds   = vae_.config().spatial_downsample_factor() * pack;
    if (cdim == 0 || vae_ds == 0 || dit_->config().in_channels == 0 || req.num_inference_steps == 0) {
        return fail(ErrorCode::InvalidArgument, "Invalid DiT/VAE dimensions or num_inference_steps");
    }
    const std::size_t target_h = std::max<std::size_t>(vae_ds, (req.height / vae_ds) * vae_ds);
    const std::size_t target_w = std::max<std::size_t>(vae_ds, (req.width  / vae_ds) * vae_ds);
    const std::size_t grid_h   = target_h / vae_ds;
    const std::size_t grid_w   = target_w / vae_ds;
    const std::size_t img_seq  = grid_h * grid_w;
    const std::size_t in_ch    = dit_->config().in_channels;
    const std::size_t lat_per_img = img_seq * in_ch;

    // 1. Encode Text / Multimodal Prompt Embeddings
    auto t0 = clock::now();
    aligned_vector<bf16> cond_txt;
    if (!req.prompt_embeds_override.empty()) {
        cond_txt = req.prompt_embeds_override;
    } else {
        auto enc = encode_prompt(req.prompt_tokens, req.mode == ImageMode::OmniEdit ? req.images : std::vector<ImageBuffer>{});
        if (!enc) return std::unexpected(enc.error());
        cond_txt = std::move(*enc);
    }
    const std::size_t cond_seq = cond_txt.size() / cdim;

    const bool do_cfg = (req.true_cfg_scale > 1.0001f) &&
                        (!req.negative_prompt_tokens.empty() || !req.neg_prompt_embeds_override.empty());
    aligned_vector<bf16> uncond_txt;
    std::size_t uncond_seq = 0;
    if (do_cfg) {
        if (!req.neg_prompt_embeds_override.empty()) {
            uncond_txt = req.neg_prompt_embeds_override;
        } else {
            auto uenc = encode_prompt(req.negative_prompt_tokens, {});
            if (!uenc) return std::unexpected(uenc.error());
            uncond_txt = std::move(*uenc);
        }
        uncond_seq = uncond_txt.size() / cdim;
    }
    auto t1 = clock::now();
    stats.cond_encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 2. Encode Input / Reference Image(s) through VAE when in ImageToImage or OmniEdit mode
    auto v0 = clock::now();
    aligned_vector<bf16> i2i_clean_latents;
    std::vector<aligned_vector<bf16>> ref_latent_vecs;
    std::vector<mdspan2d<const bf16>> ref_latent_views;
    std::vector<std::pair<std::size_t, std::size_t>> ref_grids;

    if (req.mode == ImageMode::ImageToImage) {
        if (req.images.empty() || !req.images[0].valid()) {
            return fail(ErrorCode::InvalidArgument, "ImageToImage mode requires at least 1 input image");
        }
        ImageBuffer resized = req.images[0].resize(target_h, target_w);
        std::size_t rgh = 0, rgw = 0;
        i2i_clean_latents = vae_.encode_to_patches(resized, pack, rgh, rgw, *planner_, *pool_);
    } else if (req.mode == ImageMode::OmniEdit) {
        for (const auto& ref_img : req.images) {
            if (!ref_img.valid()) continue;
            std::size_t rh = std::max<std::size_t>(vae_ds, (ref_img.height / vae_ds) * vae_ds);
            std::size_t rw = std::max<std::size_t>(vae_ds, (ref_img.width  / vae_ds) * vae_ds);
            ImageBuffer resized = ref_img.resize(rh, rw);
            std::size_t rgh = 0, rgw = 0;
            ref_latent_vecs.push_back(vae_.encode_to_patches(resized, pack, rgh, rgw, *planner_, *pool_));
            ref_grids.push_back({rgh, rgw});
        }
        for (std::size_t i = 0; i < ref_latent_vecs.size(); ++i) {
            std::size_t n_tok = ref_grids[i].first * ref_grids[i].second;
            ref_latent_views.emplace_back(ref_latent_vecs[i].data(), n_tok, in_ch);
        }
    }
    auto v1 = clock::now();
    stats.vae_encode_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();

    // 3. Build Step-0 Locked Prefix KV-Cache(s) (computed ONCE for all B images & all steps!)
    auto p0 = clock::now();
    DiTPrefixCache cond_prefix, uncond_prefix;
    dit_->build_prefix_cache(
        mdspan2d<const bf16>(cond_txt.data(), cond_seq, cdim),
        ref_latent_views, ref_grids, cond_prefix, *planner_, *pool_);
    if (do_cfg) {
        dit_->build_prefix_cache(
            mdspan2d<const bf16>(uncond_txt.data(), uncond_seq, cdim),
            ref_latent_views, ref_grids, uncond_prefix, *planner_, *pool_);
    }
    auto p1 = clock::now();
    stats.prefix_kv_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

    // 4. Batched Flow-Matching Euler Denoising Loop (`M = B * img_seq` tokens per step!)
    float eff_strength = (req.mode == ImageMode::ImageToImage) ? req.strength : 1.0f;
    auto sched = scheduler_.build_schedule(req.num_inference_steps, img_seq, eff_strength);
    stats.steps_executed = sched.timesteps.size();

    aligned_vector<bf16> latents(B * lat_per_img);
    aligned_vector<bf16> tmp_lat;
    for (std::size_t b = 0; b < B; ++b) {
        FlowMatchEulerScheduler::init_latents(
            tmp_lat, lat_per_img, req.seed + b,
            (req.mode == ImageMode::ImageToImage) ? i2i_clean_latents.data() : nullptr,
            sched.sigmas[0]);
        std::memcpy(latents.data() + b * lat_per_img, tmp_lat.data(), lat_per_img * sizeof(bf16));
    }

    aligned_vector<bf16> vel_cond(B * lat_per_img);
    aligned_vector<bf16> vel_uncond(do_cfg ? B * lat_per_img : 0);

    const std::size_t target_sid = cond_seq + ref_latent_views.size() + 1;
    auto d0 = clock::now();
    for (std::size_t s = 0; s < sched.timesteps.size(); ++s) {
        auto s0 = clock::now();
        const float t_cur = sched.timesteps[s];

        dit_->forward_denoise_batch(
            mdspan2d<bf16>(vel_cond.data(), B * img_seq, in_ch),
            mdspan2d<const bf16>(latents.data(), B * img_seq, in_ch),
            B, grid_h, grid_w, target_sid, t_cur, cond_prefix, *planner_, *pool_);

        if (do_cfg) {
            const std::size_t u_sid = uncond_seq + ref_latent_views.size() + 1;
            dit_->forward_denoise_batch(
                mdspan2d<bf16>(vel_uncond.data(), B * img_seq, in_ch),
                mdspan2d<const bf16>(latents.data(), B * img_seq, in_ch),
                B, grid_h, grid_w, u_sid, t_cur, uncond_prefix, *planner_, *pool_);

            const float cfg = req.true_cfg_scale;
            for (std::size_t i = 0; i < vel_cond.size(); ++i) {
                float vc = vel_cond[i].to_float();
                float vu = vel_uncond[i].to_float();
                vel_cond[i] = bf16::from_float(vu + cfg * (vc - vu));
            }
        }

        FlowMatchEulerScheduler::step(latents, vel_cond.data(), sched.sigmas[s], sched.sigmas[s + 1]);
        auto s1 = clock::now();
        if (req.on_step) {
            req.on_step(s + 1, sched.timesteps.size(),
                        std::chrono::duration<double, std::milli>(s1 - s0).count());
        }
    }
    auto d1 = clock::now();
    stats.denoise_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();

    // 5. Decode all B Final Latents via AutoencoderKLQwenImage -> RGBA ImageBuffers
    auto dec0 = clock::now();
    std::vector<ImageBuffer> out_imgs;
    out_imgs.reserve(B);
    aligned_vector<bf16> one_lat(lat_per_img);
    for (std::size_t b = 0; b < B; ++b) {
        std::memcpy(one_lat.data(), latents.data() + b * lat_per_img, lat_per_img * sizeof(bf16));
        out_imgs.push_back(vae_.decode_from_patches(one_lat, grid_h, grid_w, pack, *planner_, *pool_));
    }
    auto dec1 = clock::now();
    stats.vae_decode_ms = std::chrono::duration<double, std::milli>(dec1 - dec0).count();

    if (stats_out) *stats_out = stats;
    return out_imgs;
}

} // namespace drex

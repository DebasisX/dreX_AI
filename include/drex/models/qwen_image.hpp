#pragma once

#include "drex/components/adaln_norm.hpp"
#include "drex/components/flow_euler_scheduler.hpp"
#include "drex/components/image_io.hpp"
#include "drex/components/nd_rope.hpp"
#include "drex/components/rms_norm.hpp"
#include "drex/components/timestep_embed.hpp"
#include "drex/components/vae_qwen_image.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/status.hpp"
#include "drex/core/types.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"
#include "drex/models/model_base.hpp"
#include "drex/runtime/runtime.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace drex {

// ============================================================================
// Qwen-Image-2.1 & Qwen-Image DiT Configuration
// Matches HuggingFace `QwenImage21Transformer2DModel` & `QwenImageTransformer2DModel`
// ============================================================================
struct QwenImageDiTConfig {
    std::string class_name          = "QwenImage21Transformer2DModel";
    std::size_t patch_size          = 1;    // 1 on 2x2-packed 64-ch latents (or 2 on 16-ch)
    std::size_t vae_pack_size       = 2;    // 16-ch VAE * 2 * 2 = 64-ch DiT input
    std::size_t in_channels         = 64;
    std::size_t out_channels        = 64;
    std::size_t num_layers          = 32;
    std::size_t attention_head_dim  = 128;
    std::size_t num_attention_heads = 32;
    std::size_t context_in_dim      = 4096; // Qwen3-VL-8B (4096) or Qwen2.5-VL-7B (3584)
    float       mlp_ratio           = 3.0f;
    std::array<std::size_t, 3> axes_dims_rope = {16, 56, 56};
    float       eps                 = 1e-6f;
    bool        causal_condition    = true; // Enables t=0 Prefix KV-Cache across all denoising steps!

    std::size_t inner_dim() const noexcept { return num_attention_heads * attention_head_dim; }
    std::size_t mlp_dim() const noexcept {
        return static_cast<std::size_t>(static_cast<float>(inner_dim()) * mlp_ratio);
    }

    static Result<QwenImageDiTConfig> from_json_file(const std::filesystem::path& path);
};

// ============================================================================
// Cached Block-Causal Prefix KV State (Text + Reference Condition Images at t=0)
// Computed ONCE at denoising step 0 and reused across all 8-40 steps!
// ============================================================================
struct DiTPrefixCache {
    std::size_t prefix_len = 0;
    std::size_t num_layers = 0;
    std::size_t inner_dim  = 0;
    aligned_vector<bf16> k_storage; // [num_layers, prefix_len, inner_dim]
    aligned_vector<bf16> v_storage; // [num_layers, prefix_len, inner_dim]

    void init(std::size_t layers, std::size_t plen, std::size_t dim) {
        num_layers = layers;
        prefix_len = plen;
        inner_dim  = dim;
        k_storage.resize(layers * plen * dim);
        v_storage.resize(layers * plen * dim);
    }

    bf16* k_layer(std::size_t l) noexcept { return k_storage.data() + l * prefix_len * inner_dim; }
    bf16* v_layer(std::size_t l) noexcept { return v_storage.data() + l * prefix_len * inner_dim; }
    const bf16* k_layer(std::size_t l) const noexcept { return k_storage.data() + l * prefix_len * inner_dim; }
    const bf16* v_layer(std::size_t l) const noexcept { return v_storage.data() + l * prefix_len * inner_dim; }
};

struct QwenImageDiTBlock {
    // Modulation (`img_mod`: SiLU -> Linear [6 * inner_dim])
    QuantLinearWeight img_mod_w;
    const float*      img_mod_b = nullptr;
    const bf16*       img_norm1_w = nullptr;
    const bf16*       img_norm2_w = nullptr;

    // Optional Dual-Stream Text Modulation (for QwenImage 1.0 dual-stream checkpoints)
    bool              dual_stream = false;
    QuantLinearWeight txt_mod_w;
    const float*      txt_mod_b = nullptr;

    // Attention (`to_q`, `to_k`, `to_v`, `to_out.0`, optional `norm_q`, `norm_k`)
    QuantLinearWeight to_q_w;
    const float*      to_q_b = nullptr;
    QuantLinearWeight to_k_w;
    const float*      to_k_b = nullptr;
    QuantLinearWeight to_v_w;
    const float*      to_v_b = nullptr;
    QuantLinearWeight to_out_w;
    const float*      to_out_b = nullptr;
    RMSNorm           norm_q;
    RMSNorm           norm_k;

    // Dual-stream text attention projections (only if dual_stream == true)
    QuantLinearWeight add_q_w, add_k_w, add_v_w, to_add_out_w;
    const float*      add_q_b = nullptr;
    const float*      add_k_b = nullptr;
    const float*      add_v_b = nullptr;
    const float*      to_add_out_b = nullptr;
    RMSNorm           norm_added_q, norm_added_k;

    // MLP (`img_mlp`: supports split SwiGLU `gate_layer + proj + out`, fused `gate_up + out`, or GELU `fc1 + fc2`)
    enum class MlpKind : std::uint8_t { SplitSwiGLU, FusedSwiGLU, GELU };
    MlpKind           mlp_kind = MlpKind::SplitSwiGLU;
    QuantLinearWeight mlp_gate_w; // or fused gate_up_w, or gelu fc1_w
    const float*      mlp_gate_b = nullptr;
    QuantLinearWeight mlp_up_w;   // proj.weight in SplitSwiGLU
    const float*      mlp_up_b = nullptr;
    QuantLinearWeight mlp_down_w; // out.weight
    const float*      mlp_down_b = nullptr;

    // Optional Dual-Stream Text MLP
    MlpKind           txt_mlp_kind = MlpKind::GELU;
    QuantLinearWeight txt_mlp_fc1_w, txt_mlp_fc2_w;
    const float*      txt_mlp_fc1_b = nullptr;
    const float*      txt_mlp_fc2_b = nullptr;
};

// ============================================================================
// Qwen-Image-2.1 Diffusion Transformer (Zero-Copy BF16 / FP8 / INT8 / GGUF!)
// ============================================================================
class QwenImageDiT {
public:
    static Result<std::unique_ptr<QwenImageDiT>> load(
        const QwenImageDiTConfig& cfg,
        const std::filesystem::path& weights_path,
        bool prefetch = true,
        WeightFormat runtime_quant = WeightFormat::Empty,
        bool pack_b = cfg::kPackB,
        ThreadPool* quant_pool = nullptr);

    const QwenImageDiTConfig& config() const noexcept { return cfg_; }

    // Step 0 Optimization: Build & lock Prefix KV-Cache for [text_cond, ref_img_0, ref_img_1, ...] at t=0!
    // `block_ends` marks the cumulative sequence lengths of each block-causal segment.
    void build_prefix_cache(
        mdspan2d<const bf16> text_embeds,
        const std::vector<mdspan2d<const bf16>>& ref_latent_blocks,
        const std::vector<std::pair<std::size_t, std::size_t>>& ref_grids_hw,
        DiTPrefixCache& cache_out,
        const RuntimePlanner& planner,
        ThreadPool& pool) const;

    // Denoise target image patches [grid_h * grid_w, in_channels] at `timestep` conditioned on `prefix_cache`!
    void forward_denoise(
        mdspan2d<bf16> velocity_out,
        mdspan2d<const bf16> noisy_latents,
        std::size_t grid_h,
        std::size_t grid_w,
        std::size_t target_stream_id,
        float timestep,
        const DiTPrefixCache& prefix_cache,
        const RuntimePlanner& planner,
        ThreadPool& pool) const;

    // Batched DiT denoise over `batch_size` latent grids packed as `[batch_size * grid_h * grid_w, in_channels]`
    void forward_denoise_batch(
        mdspan2d<bf16> velocity_out,
        mdspan2d<const bf16> noisy_latents,
        std::size_t batch_size,
        std::size_t grid_h,
        std::size_t grid_w,
        std::size_t target_stream_id,
        float timestep,
        const DiTPrefixCache& prefix_cache,
        const RuntimePlanner& planner,
        ThreadPool& pool) const;

private:
    QwenImageDiT() = default;

    Result<void> bind_from_safetensors();
    Result<void> bind_from_gguf();
    void apply_quant_and_pack(WeightFormat target_fmt, bool pack_b, ThreadPool* pool);

    void run_mlp(
        mdspan2d<bf16> out,
        mdspan2d<const bf16> x,
        QwenImageDiTBlock::MlpKind kind,
        const QuantLinearWeight& w_gate, const float* b_gate,
        const QuantLinearWeight& w_up,   const float* b_up,
        const QuantLinearWeight& w_down, const float* b_down,
        const RuntimePlanner& planner,
        ThreadPool& pool) const;

    QwenImageDiTConfig cfg_;
    SafetensorsArchive st_archive_;
    GgufArchive        gguf_archive_;
    std::vector<aligned_vector<bf16>> aux_bf16_;
    std::vector<aligned_vector<float>> aux_f32_;
    std::vector<numa::NumaBuffer<std::uint8_t>> quant_arena_;

    QuantLinearWeight img_in_w_;
    const float*      img_in_b_ = nullptr;
    QuantLinearWeight txt_in_w_;
    const float*      txt_in_b_ = nullptr;
    RMSNorm           txt_norm_;

    TimestepEmbedder  time_embed_;
    AxialRopeTable    rope_;
    std::vector<QwenImageDiTBlock> blocks_;

    QuantLinearWeight norm_out_mod_w_; // [2 * inner_dim, inner_dim] (scale, shift)
    const float*      norm_out_mod_b_ = nullptr;
    QuantLinearWeight proj_out_w_;     // [out_channels, inner_dim]
    const float*      proj_out_b_ = nullptr;

    struct DenoiseScratch {
        aligned_vector<bf16> hidden, normed, q_img, k_img, v_img, attn_out, delta;
    };
    mutable DenoiseScratch scratch_;
};

// ============================================================================
// End-to-End Qwen-Image-2.1 Unified Pipeline:
//   1. Text-to-Image       (Mode::TextToImage)
//   2. Image-to-Image      (Mode::ImageToImage)
//   3. Image+Text-to-Image (Mode::OmniEdit — 1 to 10 reference images!)
// ============================================================================
enum class ImageMode : std::uint8_t {
    TextToImage  = 0,
    ImageToImage = 1,
    OmniEdit     = 2,
};

struct ImageGenRequest {
    ImageMode mode = ImageMode::TextToImage;

    // Prompt tokens (from Qwen3-VL / Qwen2.5-VL Python tokenizer) OR pre-computed embeddings
    std::vector<std::size_t> prompt_tokens;
    std::vector<std::size_t> negative_prompt_tokens;
    aligned_vector<bf16>     prompt_embeds_override;     // optional [seq, context_in_dim]
    aligned_vector<bf16>     neg_prompt_embeds_override; // optional [seq, context_in_dim]

    // Input image(s):
    //   - For ImageToImage: `images[0]` is the source image denoised with `strength`
    //   - For OmniEdit:     `images[0..k]` are reference condition images preserved via Prefix KV-Cache + VLM!
    std::vector<ImageBuffer> images;

    std::size_t width               = 512;
    std::size_t height              = 512;
    std::size_t num_inference_steps = 20;
    std::size_t batch_size          = 1;    // Number of images generated in one batched DiT pass!
    float       true_cfg_scale      = 4.0f; // 1.0 = disable CFG (fast Turbo 8-step mode!)
    float       strength            = 0.75f; // Used in ImageToImage mode (0.0..1.0)
    std::uint64_t seed              = 42;

    std::function<void(std::size_t step, std::size_t total_steps, double step_ms)> on_step;
};

struct ImageGenStats {
    double cond_encode_ms = 0.0;
    double vae_encode_ms  = 0.0;
    double prefix_kv_ms   = 0.0;
    double denoise_ms     = 0.0;
    double vae_decode_ms  = 0.0;
    std::size_t steps_executed = 0;
};

class QwenImagePipeline {
public:
    explicit QwenImagePipeline(const RuntimeOptions& opts = {});

    // Load from a unified directory (containing transformer/, vae/, text_encoder/ subfolders)
    // OR load individual component paths directly!
    Status load_pipeline(const std::filesystem::path& root_dir);

    Status load_components(
        const QwenImageDiTConfig& dit_cfg,
        const std::filesystem::path& dit_weights_path,
        const VaeConfig& vae_cfg,
        const std::filesystem::path& vae_weights_path,
        const std::filesystem::path& text_encoder_dir = "");

    Result<ImageBuffer> generate(const ImageGenRequest& req, ImageGenStats* stats_out = nullptr);
    Result<std::vector<ImageBuffer>> generate_batch(const ImageGenRequest& req, ImageGenStats* stats_out = nullptr);

    const HardwareProfile& hw_profile() const noexcept { return planner_->hw(); }
    const QwenImageDiT*    dit() const noexcept        { return dit_.get(); }
    const QwenImageVae*    vae() const noexcept        { return &vae_; }

private:
    Result<aligned_vector<bf16>> encode_prompt(
        std::span<const std::size_t> tokens,
        const std::vector<ImageBuffer>& ref_images);

    RuntimeOptions opts_;
    std::unique_ptr<RuntimePlanner>            planner_;
    std::unique_ptr<ThreadPool>                pool_;
    std::unique_ptr<hal::HeterogeneousPlanner> hetero_planner_;
    std::unique_ptr<hal::WeightShardCache>     shard_cache_;
    struct HeteroHookCtx {
        hal::HeterogeneousPlanner* planner = nullptr;
        hal::WeightShardCache*     cache   = nullptr;
    } hetero_ctx_{};

    std::unique_ptr<IModel>       text_encoder_; // Qwen3-VL / Qwen2.5-VL (optional if embeds provided)
    std::unique_ptr<QwenImageDiT> dit_;
    QwenImageVae                  vae_;
    FlowMatchEulerScheduler       scheduler_;
};

} // namespace drex

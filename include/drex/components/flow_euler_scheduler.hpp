#pragma once

#include "drex/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace drex {

// ============================================================================
// FlowMatchEulerDiscreteScheduler (with Dynamic Resolution Time-Shifting)
// Supports:
//   - Text-to-Image  (strength = 1.0, full trajectory sigma: 1.0 -> 0.0)
//   - Image-to-Image (strength in (0, 1], starts from (1 - sigma_s)*z_clean + sigma_s*noise)
//   - Omni Edit      (full trajectory conditioned on clean prefix latents + text)
// ============================================================================
struct FlowSchedulerConfig {
    float       base_shift       = 0.5f;
    float       max_shift        = 1.15f;
    std::size_t base_image_seq   = 256;
    std::size_t max_image_seq    = 4096;
    bool        use_dynamic_shifting = true;
    float       num_train_timesteps  = 1000.0f;
};

class FlowMatchEulerScheduler {
public:
    explicit FlowMatchEulerScheduler(FlowSchedulerConfig cfg = {}) noexcept : cfg_(cfg) {}

    struct Schedule {
        std::vector<float> sigmas;    // length = active_steps + 1 (ends with 0.0f)
        std::vector<float> timesteps; // length = active_steps (in [0, 1000])
    };

    Schedule build_schedule(std::size_t num_inference_steps,
                            std::size_t image_seq_len,
                            float strength = 1.0f) const
    {
        const std::size_t steps = std::max<std::size_t>(1, num_inference_steps);
        float mu = cfg_.base_shift;
        if (cfg_.use_dynamic_shifting) {
            float m = (cfg_.max_shift - cfg_.base_shift) /
                      static_cast<float>(cfg_.max_image_seq - cfg_.base_image_seq);
            float b = cfg_.base_shift - m * static_cast<float>(cfg_.base_image_seq);
            mu = std::clamp(static_cast<float>(image_seq_len) * m + b, cfg_.base_shift, cfg_.max_shift);
        }

        std::vector<float> full_sigmas(steps + 1);
        for (std::size_t i = 0; i < steps; ++i) {
            float raw_sigma = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
            if (cfg_.use_dynamic_shifting && raw_sigma > 0.0f && raw_sigma < 1.0f) {
                float emu = std::exp(mu);
                full_sigmas[i] = emu / (emu + std::pow(1.0f / raw_sigma - 1.0f, 1.0f));
            } else {
                full_sigmas[i] = raw_sigma;
            }
        }
        full_sigmas[steps] = 0.0f;

        // Image-to-Image truncation according to `strength` in (0, 1]
        strength = std::clamp(strength, 0.05f, 1.0f);
        std::size_t active_steps = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::round(static_cast<float>(steps) * strength)));
        std::size_t start_idx = steps - active_steps;

        Schedule sched;
        sched.sigmas.assign(full_sigmas.begin() + start_idx, full_sigmas.end());
        sched.timesteps.resize(active_steps);
        for (std::size_t i = 0; i < active_steps; ++i) {
            sched.timesteps[i] = sched.sigmas[i] * cfg_.num_train_timesteps;
        }
        return sched;
    }

    // Initialize starting latents:
    //   - T2I / Edit: pure Gaussian noise z ~ N(0, I)
    //   - I2I:        z = (1 - sigma_0) * clean_latents + sigma_0 * noise
    static void init_latents(
        aligned_vector<bf16>& latents_out,
        std::size_t numel,
        std::uint64_t seed,
        const bf16* clean_latents = nullptr,
        float start_sigma = 1.0f)
    {
        latents_out.resize(numel);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> norm(0.0f, 1.0f);

        for (std::size_t i = 0; i < numel; ++i) {
            float eps = norm(rng);
            float z   = clean_latents
                            ? ((1.0f - start_sigma) * clean_latents[i].to_float() + start_sigma * eps)
                            : eps;
            latents_out[i] = bf16::from_float(z);
        }
    }

    // Single Flow-Matching Euler ODE step: z_{i+1} = z_i + (sigma_{i+1} - sigma_i) * velocity
    static void step(aligned_vector<bf16>& latents,
                     const bf16* velocity,
                     float sigma_cur,
                     float sigma_next) noexcept
    {
        const float dt = sigma_next - sigma_cur;
        const std::size_t n = latents.size();
        for (std::size_t i = 0; i < n; ++i) {
            float z = latents[i].to_float() + dt * velocity[i].to_float();
            latents[i] = bf16::from_float(z);
        }
    }

private:
    FlowSchedulerConfig cfg_;
};

} // namespace drex

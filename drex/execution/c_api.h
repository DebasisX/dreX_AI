#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(DREX_BUILDING_DLL)
#    define DREX_API __declspec(dllexport)
#  elif defined(DREX_USE_DLL)
#    define DREX_API __declspec(dllimport)
#  else
#    define DREX_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define DREX_API __attribute__((visibility("default")))
#else
#  define DREX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DREX_HW_CPU 1u
#define DREX_HW_GPU 2u
#define DREX_HW_NPU 4u
#define DREX_HW_ALL 7u

typedef struct drex_runtime_handle drex_runtime_t;
typedef struct drex_image_handle   drex_image_t;

typedef struct drex_sampling_params {
    float    temperature;
    uint32_t top_k;
    float    top_p;
    float    min_p;
    float    repeat_penalty;
    uint32_t repeat_last_n;
    uint64_t seed;
    float    presence_penalty;   /* 0 = off; subtracted from tokens already generated (output only) */
    float    frequency_penalty;  /* 0 = off; subtracted once per previous occurrence in the output */
} drex_sampling_params_t;

typedef void (*drex_token_callback_t)(uint64_t token_id, void* user_data);

typedef struct drex_stats {
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   prefill_tok_s;
    double   decode_tok_s;
    uint64_t gpu_ops;
    uint64_t total_ops;
    double   gpu_row_pct;
    double   itl_p50_ms;
    double   itl_p95_ms;
    uint8_t  active_hw_mask;
} drex_stats_t;

DREX_API drex_sampling_params_t drex_sampling_default(void);

/* Create / Destroy LLM & VLM Runtime */
DREX_API drex_runtime_t* drex_create(const char* hw_profile_json_path, size_t max_seq_len);
DREX_API drex_runtime_t* drex_create_ex(const char* hw_profile_json_path, size_t max_seq_len,
                                     size_t max_batch_size, const char* target_dtype, int pack_b);
DREX_API drex_runtime_t* drex_create_v2(const char* hw_profile_json_path, size_t max_seq_len,
                                     size_t max_batch_size, const char* target_dtype, int pack_b, uint8_t hw_mask);
DREX_API void           drex_destroy(drex_runtime_t* rt);

/* Hardware Subset Control (`DREX_HW_CPU`, `DREX_HW_GPU`, `DREX_HW_NPU`, `DREX_HW_ALL`, or bitwise OR) */
DREX_API int            drex_set_hw_mask(drex_runtime_t* rt, uint8_t hw_mask);
DREX_API uint8_t        drex_get_hw_mask(drex_runtime_t* rt);
DREX_API int            drex_get_placement_summary(drex_runtime_t* rt, char* out_buf, size_t buf_size);
DREX_API size_t         drex_vocab_size(drex_runtime_t* rt);

/* Load HuggingFace dir or standalone GGUF (target & optional speculative draft) */
DREX_API int            drex_load_model(drex_runtime_t* rt, const char* model_dir);
DREX_API int            drex_load_draft_model(drex_runtime_t* rt, const char* draft_model_path);

/* Single-sequence Inference (legacy temperature-only + extended sampling) */
DREX_API int64_t        drex_prefill(drex_runtime_t* rt, const uint64_t* tokens, size_t num_tokens, float temperature);
DREX_API int64_t        drex_decode_next(drex_runtime_t* rt, uint64_t token_id, float temperature);
DREX_API int64_t        drex_prefill_ex(drex_runtime_t* rt, const uint64_t* tokens, size_t num_tokens,
                                        const drex_sampling_params_t* sampling);
DREX_API int64_t        drex_decode_next_ex(drex_runtime_t* rt, uint64_t token_id,
                                            const drex_sampling_params_t* sampling);

/* Streaming, Speculative Decoding & Raw Logits */
DREX_API int            drex_generate_stream(drex_runtime_t* rt, const uint64_t* prompt_tokens, size_t prompt_len,
                                             size_t max_new_tokens, const drex_sampling_params_t* sampling,
                                             drex_token_callback_t on_token, void* user_data,
                                             uint64_t* out_tokens, size_t* out_len);
DREX_API int            drex_generate_speculative(drex_runtime_t* rt, const uint64_t* prompt_tokens, size_t prompt_len,
                                                  size_t max_new_tokens, size_t draft_k,
                                                  const drex_sampling_params_t* sampling,
                                                  drex_token_callback_t on_token, void* user_data,
                                                  uint64_t* out_tokens, size_t* out_len);
DREX_API int            drex_forward_logits(drex_runtime_t* rt, const uint64_t* tokens, size_t num_tokens,
                                            float* out_logits, size_t logits_cap);

/* Multi-sequence Batched Inference (`B >= 1`) */
DREX_API int            drex_prefill_batch(drex_runtime_t* rt, const uint64_t* flat_tokens, const size_t* seq_lens,
                                         size_t batch_size, float temperature, int64_t* out_next_tokens);
DREX_API int            drex_decode_batch(drex_runtime_t* rt, const uint64_t* tokens, size_t batch_size,
                                        float temperature, int64_t* out_next_tokens);
DREX_API int            drex_generate_batch(drex_runtime_t* rt, const uint64_t* flat_prompts, const size_t* prompt_lens,
                                          size_t batch_size, size_t max_new_tokens, float temperature,
                                          uint64_t* out_tokens, size_t* out_lens);
DREX_API int            drex_prefill_batch_ex(drex_runtime_t* rt, const uint64_t* flat_tokens, const size_t* seq_lens,
                                            size_t batch_size, const drex_sampling_params_t* sampling,
                                            int64_t* out_next_tokens);
DREX_API int            drex_decode_batch_ex(drex_runtime_t* rt, const uint64_t* tokens, size_t batch_size,
                                           const drex_sampling_params_t* sampling, int64_t* out_next_tokens);
DREX_API int            drex_generate_batch_ex(drex_runtime_t* rt, const uint64_t* flat_prompts, const size_t* prompt_lens,
                                             size_t batch_size, size_t max_new_tokens,
                                             const drex_sampling_params_t* sampling,
                                             uint64_t* out_tokens, size_t* out_lens);

DREX_API void           drex_reset(drex_runtime_t* rt);
DREX_API int            drex_is_eos(drex_runtime_t* rt, uint64_t token_id);
DREX_API int            drex_get_stats(drex_runtime_t* rt, drex_stats_t* out_stats);
DREX_API int            drex_get_compiled_config(char* out_buf, size_t buf_size);
DREX_API const char*    drex_last_error(drex_runtime_t* rt);
DREX_API const char*    drex_version(void);  /* library version, e.g. "5.0.0"; static string */

/* Execution strategy: measured on this machine, stored per user, reused on later starts.
 * Modes: "auto" (stored strategy, else up to startup_budget_s of tuning while loading), "quick", "deep",
 * "verify", "off", "offline". Without drex_set_tune_options the DREX_TUNE environment variable decides, else auto. */
typedef struct drex_tune_options {
    size_t      struct_size;        /* sizeof(drex_tune_options_t): later versions only append fields */
    const char* mode;               /* NULL = DREX_TUNE, else auto */
    double      startup_budget_s;   /* 0 = default (10) */
    double      deep_budget_s;      /* 0 = default (900) */
    size_t      prompt_tokens;      /* typical prompt length, 0 = default (128) */
    const char* cache_dir;          /* NULL = per-user default */
    size_t expected_decode_steps; /* zero preserves the default */
    const size_t* prepare_lengths; /* deep only, copied by drex_set_tune_options */
    size_t prepare_count;
    const char* benchmark_pin; /* optional backend:index:placement[:shared] */
    /* Optional trusted prefill example. Both arrays are copied. */
    const size_t* validation_tokens;
    size_t validation_count;
    const float* validation_logits;
    size_t validation_vocab;
} drex_tune_options_t;

DREX_API int            drex_set_tune_options(drex_runtime_t* rt, const drex_tune_options_t* opts); /* before drex_load_model */
DREX_API int            drex_tune(drex_runtime_t* rt, const char* mode);  /* between requests; drops the current sequence */
DREX_API int            drex_cancel_tuning(drex_runtime_t* rt);           /* from another thread while drex_tune runs */
/* Both return the full length without the terminator; call again with a larger buffer if it did not fit */
DREX_API int            drex_get_strategy_summary(drex_runtime_t* rt, char* out_buf, size_t buf_size);
DREX_API int            drex_get_strategy_report(drex_runtime_t* rt, char* out_buf, size_t buf_size); /* JSON */

/* Qwen-Image-2.1 Batched Diffusion Pipeline C ABI */
DREX_API drex_image_t*   drex_image_create(const char* hw_profile_json_path,
                                        const char* dit_path, const char* dit_config,
                                        const char* vae_dir, const char* text_encoder_dir,
                                        const char* target_dtype, int pack_b);
DREX_API drex_image_t*   drex_image_create_ex(const char* hw_profile_json_path,
                                           const char* dit_path, const char* dit_config,
                                           const char* vae_dir, const char* text_encoder_dir,
                                           const char* target_dtype, int pack_b, uint8_t hw_mask);
DREX_API int            drex_image_t2i_batch(drex_image_t* img, const float* text_embeds_f32,
                                           size_t text_len, size_t text_dim,
                                           size_t width, size_t height, size_t steps,
                                           size_t batch_size, uint64_t seed, uint8_t* out_rgba_buf);
DREX_API void           drex_image_destroy(drex_image_t* img);
DREX_API const char*    drex_image_last_error(drex_image_t* img);

#ifdef __cplusplus
}
#endif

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

typedef struct drex_runtime_handle drex_runtime_t;
typedef struct drex_image_handle   drex_image_t;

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
} drex_stats_t;

/* Create / Destroy LLM & VLM Runtime */
DREX_API drex_runtime_t* drex_create(const char* hw_profile_json_path, size_t max_seq_len);
DREX_API drex_runtime_t* drex_create_ex(const char* hw_profile_json_path, size_t max_seq_len,
                                     size_t max_batch_size, const char* target_dtype, int pack_b);
DREX_API void           drex_destroy(drex_runtime_t* rt);

/* Load HuggingFace dir or standalone GGUF (target & optional speculative draft) */
DREX_API int            drex_load_model(drex_runtime_t* rt, const char* model_dir);
DREX_API int            drex_load_draft_model(drex_runtime_t* rt, const char* draft_model_path);

/* Single-sequence Inference */
DREX_API int64_t        drex_prefill(drex_runtime_t* rt, const uint64_t* tokens, size_t num_tokens, float temperature);
DREX_API int64_t        drex_decode_next(drex_runtime_t* rt, uint64_t token_id, float temperature);

/* Multi-sequence Batched Inference (`B >= 1`) */
DREX_API int            drex_prefill_batch(drex_runtime_t* rt, const uint64_t* flat_tokens, const size_t* seq_lens,
                                         size_t batch_size, float temperature, int64_t* out_next_tokens);
DREX_API int            drex_decode_batch(drex_runtime_t* rt, const uint64_t* tokens, size_t batch_size,
                                        float temperature, int64_t* out_next_tokens);
DREX_API int            drex_generate_batch(drex_runtime_t* rt, const uint64_t* flat_prompts, const size_t* prompt_lens,
                                          size_t batch_size, size_t max_new_tokens, float temperature,
                                          uint64_t* out_tokens, size_t* out_lens);

DREX_API void           drex_reset(drex_runtime_t* rt);
DREX_API int            drex_is_eos(drex_runtime_t* rt, uint64_t token_id);
DREX_API int            drex_get_stats(drex_runtime_t* rt, drex_stats_t* out_stats);
DREX_API int            drex_get_compiled_config(char* out_buf, size_t buf_size);
DREX_API const char*    drex_last_error(drex_runtime_t* rt);

/* Qwen-Image-2.1 Batched Diffusion Pipeline C ABI */
DREX_API drex_image_t*   drex_image_create(const char* hw_profile_json_path,
                                        const char* dit_path, const char* dit_config,
                                        const char* vae_dir, const char* text_encoder_dir,
                                        const char* target_dtype, int pack_b);
DREX_API int            drex_image_t2i_batch(drex_image_t* img, const float* text_embeds_f32,
                                           size_t text_len, size_t text_dim,
                                           size_t width, size_t height, size_t steps,
                                           size_t batch_size, uint64_t seed, uint8_t* out_rgba_buf);
DREX_API void           drex_image_destroy(drex_image_t* img);
DREX_API const char*    drex_image_last_error(drex_image_t* img);

#ifdef __cplusplus
}
#endif

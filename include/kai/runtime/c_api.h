#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(KAI_BUILDING_DLL)
#    define KAI_API __declspec(dllexport)
#  elif defined(KAI_USE_DLL)
#    define KAI_API __declspec(dllimport)
#  else
#    define KAI_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define KAI_API __attribute__((visibility("default")))
#else
#  define KAI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kai_runtime_handle kai_runtime_t;
typedef struct kai_image_handle   kai_image_t;

typedef struct kai_stats {
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   prefill_tok_s;
    double   decode_tok_s;
} kai_stats_t;

/* Create / Destroy LLM & VLM Runtime */
KAI_API kai_runtime_t* kai_create(const char* hw_profile_json_path, size_t max_seq_len);
KAI_API kai_runtime_t* kai_create_ex(const char* hw_profile_json_path, size_t max_seq_len,
                                     size_t max_batch_size, const char* target_dtype, int pack_b);
KAI_API void           kai_destroy(kai_runtime_t* rt);

/* Load HuggingFace dir or standalone GGUF (target & optional speculative draft) */
KAI_API int            kai_load_model(kai_runtime_t* rt, const char* model_dir);
KAI_API int            kai_load_draft_model(kai_runtime_t* rt, const char* draft_model_path);

/* Single-sequence Inference */
KAI_API int64_t        kai_prefill(kai_runtime_t* rt, const uint64_t* tokens, size_t num_tokens, float temperature);
KAI_API int64_t        kai_decode_next(kai_runtime_t* rt, uint64_t token_id, float temperature);

/* Multi-sequence Batched Inference (`B >= 1`) */
KAI_API int            kai_prefill_batch(kai_runtime_t* rt, const uint64_t* flat_tokens, const size_t* seq_lens,
                                         size_t batch_size, float temperature, int64_t* out_next_tokens);
KAI_API int            kai_decode_batch(kai_runtime_t* rt, const uint64_t* tokens, size_t batch_size,
                                        float temperature, int64_t* out_next_tokens);
KAI_API int            kai_generate_batch(kai_runtime_t* rt, const uint64_t* flat_prompts, const size_t* prompt_lens,
                                          size_t batch_size, size_t max_new_tokens, float temperature,
                                          uint64_t* out_tokens, size_t* out_lens);

KAI_API void           kai_reset(kai_runtime_t* rt);
KAI_API int            kai_is_eos(kai_runtime_t* rt, uint64_t token_id);
KAI_API int            kai_get_stats(kai_runtime_t* rt, kai_stats_t* out_stats);
KAI_API int            kai_get_compiled_config(char* out_buf, size_t buf_size);
KAI_API const char*    kai_last_error(kai_runtime_t* rt);

/* Qwen-Image-2.1 Batched Diffusion Pipeline C ABI */
KAI_API kai_image_t*   kai_image_create(const char* hw_profile_json_path,
                                        const char* dit_path, const char* dit_config,
                                        const char* vae_dir, const char* text_encoder_dir,
                                        const char* target_dtype, int pack_b);
KAI_API int            kai_image_t2i_batch(kai_image_t* img, const float* text_embeds_f32,
                                           size_t text_len, size_t text_dim,
                                           size_t width, size_t height, size_t steps,
                                           size_t batch_size, uint64_t seed, uint8_t* out_rgba_buf);
KAI_API void           kai_image_destroy(kai_image_t* img);
KAI_API const char*    kai_image_last_error(kai_image_t* img);

#ifdef __cplusplus
}
#endif

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kai_runtime_handle kai_runtime_t;

kai_runtime_t* kai_create(const char* hw_profile_json_path, size_t max_seq_len);
void           kai_destroy(kai_runtime_t* rt);

int            kai_load_model(kai_runtime_t* rt, const char* model_dir);
int            kai_load_draft_model(kai_runtime_t* rt, const char* draft_model_path);
int64_t        kai_prefill(kai_runtime_t* rt, const uint64_t* tokens, size_t num_tokens, float temperature);
int64_t        kai_decode_next(kai_runtime_t* rt, uint64_t token_id, float temperature);
void           kai_reset(kai_runtime_t* rt);
int            kai_is_eos(kai_runtime_t* rt, uint64_t token_id);
const char*    kai_last_error(kai_runtime_t* rt);

#ifdef __cplusplus
}
#endif

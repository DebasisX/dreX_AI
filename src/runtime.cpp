#include "kai/runtime/runtime.hpp"
#include "kai/runtime/c_api.h"

#include <algorithm>
#include <chrono>

namespace kai {

namespace {

// Fast rolling Prompt-Lookup / N-gram drafter (zero extra RAM, zero model weights!):
// Searches `history` from newest to oldest for a suffix matching the last 3 or 2 tokens
// and proposes up to `max_k` continuation tokens. Returns empty vector if no match,
// guaranteeing ZERO wasted target verification FLOPs on non-matching steps!
std::vector<std::size_t> draft_ngram_lookup(const std::vector<std::size_t>& history,
                                            std::size_t max_k) {
    std::vector<std::size_t> draft;
    if (max_k == 0 || history.size() < 4) return draft;

    const std::size_t N = history.size();
    for (std::size_t n_len : {std::size_t{4}, std::size_t{3}}) {
        if (N < n_len + 2) continue;
        const std::size_t pat_start = N - n_len;
        // Scan backwards from N - n_len - 1 down to 0 so recent context takes priority
        for (std::size_t pos = N - n_len - 1; ; --pos) {
            bool match = true;
            for (std::size_t j = 0; j < n_len; ++j) {
                if (history[pos + j] != history[pat_start + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                std::size_t next_idx = pos + n_len;
                while (draft.size() < max_k && next_idx < pat_start) {
                    draft.push_back(history[next_idx++]);
                }
                if (!draft.empty()) return draft;
            }
            if (pos == 0) break;
        }
    }
    return draft;
}

} // namespace

KaiRuntime::KaiRuntime(const RuntimeOptions& opts) : opts_(opts) {
    register_qwen2_model();

    HardwareProfile hw;
    if (!opts.hw_profile_path.empty() && std::filesystem::exists(opts.hw_profile_path)) {
        auto loaded = HardwareProfile::load_json(opts.hw_profile_path);
        if (loaded) hw = std::move(*loaded);
        else        hw = HardwareProfile::probe_live();
    } else {
        hw = HardwareProfile::probe_live();
    }

    planner_ = std::make_unique<RuntimePlanner>(hw);
    pool_    = std::make_unique<ThreadPool>(planner_->hw());
}

Result<std::unique_ptr<IModel>> KaiRuntime::load_model_impl(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(model_path) && model_path.extension() == ".gguf") {
        auto garch = GgufArchive::open(model_path, opts_.prefetch_mmap);
        if (!garch) return std::unexpected(garch.error());
        auto cfg = ModelConfig::from_gguf(*garch);
        if (!cfg) return std::unexpected(cfg.error());
        return ModelRegistry::instance().create_from_gguf(*cfg, std::move(*garch), opts_.max_seq_len);
    }

    if (fs::is_directory(model_path)) {
        // Check if directory holds a .gguf checkpoint without safetensors
        fs::path found_gguf;
        bool has_safetensors = false;
        for (const auto& entry : fs::directory_iterator(model_path)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension();
            if (ext == ".safetensors") has_safetensors = true;
            else if (ext == ".gguf" && found_gguf.empty()) found_gguf = entry.path();
        }
        if (!has_safetensors && !found_gguf.empty()) {
            auto garch = GgufArchive::open(found_gguf, opts_.prefetch_mmap);
            if (!garch) return std::unexpected(garch.error());
            if (fs::exists(model_path / "config.json")) {
                auto cfg = ModelConfig::from_json_file(model_path / "config.json");
                if (!cfg) return std::unexpected(cfg.error());
                return ModelRegistry::instance().create_from_gguf(*cfg, std::move(*garch), opts_.max_seq_len);
            }
            auto cfg = ModelConfig::from_gguf(*garch);
            if (!cfg) return std::unexpected(cfg.error());
            return ModelRegistry::instance().create_from_gguf(*cfg, std::move(*garch), opts_.max_seq_len);
        }
    }

    auto cfg_path = model_path / "config.json";
    auto cfg = ModelConfig::from_json_file(cfg_path);
    if (!cfg) return std::unexpected(cfg.error());
    return load_model_cfg_impl(*cfg, model_path);
}

Result<std::unique_ptr<IModel>> KaiRuntime::load_model_cfg_impl(
    const ModelConfig& cfg, const std::filesystem::path& weights_path)
{
    if (std::filesystem::is_regular_file(weights_path) && weights_path.extension() == ".gguf") {
        auto garch = GgufArchive::open(weights_path, opts_.prefetch_mmap);
        if (!garch) return std::unexpected(garch.error());
        return ModelRegistry::instance().create_from_gguf(cfg, std::move(*garch), opts_.max_seq_len);
    }

    auto archive = SafetensorsArchive::open(weights_path, opts_.prefetch_mmap);
    if (!archive) return std::unexpected(archive.error());
    return ModelRegistry::instance().create(cfg, std::move(*archive), opts_.max_seq_len,
                                            opts_.runtime_quant, pool_.get());
}

Status KaiRuntime::load_model(const std::filesystem::path& model_path) {
    auto m = load_model_impl(model_path);
    if (!m) return std::unexpected(m.error());
    model_ = std::move(*m);
    return {};
}

Status KaiRuntime::load_model(const ModelConfig& cfg, const std::filesystem::path& weights_path) {
    auto m = load_model_cfg_impl(cfg, weights_path);
    if (!m) return std::unexpected(m.error());
    model_ = std::move(*m);
    return {};
}

Status KaiRuntime::load_draft_model(const std::filesystem::path& draft_model_path) {
    auto dm = load_model_impl(draft_model_path);
    if (!dm) return std::unexpected(dm.error());
    draft_model_ = std::move(*dm);
    return {};
}

Status KaiRuntime::load_draft_model(const ModelConfig& cfg, const std::filesystem::path& weights_path) {
    auto dm = load_model_cfg_impl(cfg, weights_path);
    if (!dm) return std::unexpected(dm.error());
    draft_model_ = std::move(*dm);
    return {};
}

Result<std::size_t> KaiRuntime::prefill(std::span<const std::size_t> tokens,
                                        const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    return model_->prefill(tokens, sampling, *planner_, *pool_);
}

Result<std::size_t> KaiRuntime::prefill_multimodal(std::span<const std::size_t> tokens,
                                                   mdspan2d<const bf16> image_patches,
                                                   std::array<std::size_t, 3> grid_thw,
                                                   const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    return model_->prefill_multimodal(tokens, image_patches, grid_thw, sampling, *planner_, *pool_);
}

Result<std::size_t> KaiRuntime::decode_next(std::size_t token_id,
                                            const SamplingParams& sampling) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    return model_->decode_next(token_id, sampling, *planner_, *pool_);
}

Result<std::vector<std::size_t>> KaiRuntime::generate(
    std::span<const std::size_t> prompt_tokens,
    std::size_t max_new_tokens,
    const SamplingParams& sampling,
    const std::function<void(std::size_t)>& on_token,
    GenerationStats* out_stats)
{
    if (draft_model_ && model_ && model_->supports_speculative() && draft_model_->supports_speculative()) {
        SpeculativeParams sp{true, 4};
        return generate_speculative(prompt_tokens, max_new_tokens, sampling, sp, on_token, out_stats);
    }

    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    model_->reset();

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    auto first = model_->prefill(prompt_tokens, sampling, *planner_, *pool_);
    auto t1 = clock::now();
    if (!first) return std::unexpected(first.error());

    std::vector<std::size_t> generated;
    generated.reserve(max_new_tokens);

    std::size_t tok = *first;
    if (max_new_tokens > 0) {
        generated.push_back(tok);
        if (on_token) on_token(tok);
    }

    auto d0 = clock::now();
    while (generated.size() < max_new_tokens && !model_->is_eos(tok)) {
        auto nxt = model_->decode_next(tok, sampling, *planner_, *pool_);
        if (!nxt) return std::unexpected(nxt.error());
        tok = *nxt;
        generated.push_back(tok);
        if (on_token) on_token(tok);
    }
    auto d1 = clock::now();

    if (out_stats) {
        *out_stats = GenerationStats{};
        out_stats->prompt_tokens    = prompt_tokens.size();
        out_stats->generated_tokens = generated.size();
        out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_stats->decode_ms  = std::chrono::duration<double, std::milli>(d1 - d0).count();
    }
    return generated;
}

Result<std::vector<std::size_t>> KaiRuntime::generate_speculative(
    std::span<const std::size_t> prompt_tokens,
    std::size_t max_new_tokens,
    const SamplingParams& sampling,
    const SpeculativeParams& spec,
    const std::function<void(std::size_t)>& on_token,
    GenerationStats* out_stats)
{
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    if (!spec.enabled || spec.draft_k == 0 || !model_->supports_speculative()) {
        return generate(prompt_tokens, max_new_tokens, sampling, on_token, out_stats);
    }

    const bool use_draft_model = (draft_model_ != nullptr && draft_model_->supports_speculative());
    model_->reset();
    if (use_draft_model) draft_model_->reset();

    SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    auto first = model_->prefill(prompt_tokens, sampling, *planner_, *pool_);
    if (!first) return std::unexpected(first.error());
    if (use_draft_model) {
        auto df = draft_model_->prefill(prompt_tokens, greedy_sp, *planner_, *pool_);
        if (!df) return std::unexpected(df.error());
    }
    auto t1 = clock::now();

    std::vector<std::size_t> generated;
    generated.reserve(max_new_tokens);

    std::vector<std::size_t> history(prompt_tokens.begin(), prompt_tokens.end());
    history.reserve(prompt_tokens.size() + max_new_tokens);

    std::size_t cur_tok = *first;
    if (max_new_tokens > 0) {
        generated.push_back(cur_tok);
        history.push_back(cur_tok);
        if (on_token) on_token(cur_tok);
    }

    // Tokens accepted by target that `draft_model_` still needs to ingest into its KV cache
    // (size 1 = {cur_tok} normally; size 2 = {last_draft, bonus_tok} after 100% batch accept!)
    std::vector<std::size_t> pending_draft = {cur_tok};
    std::size_t total_proposed = 0;
    std::size_t total_accepted = 0;
    std::size_t verify_steps   = 0;

    auto d0 = clock::now();
    while (generated.size() < max_new_tokens && !model_->is_eos(cur_tok)) {
        const std::size_t rem = max_new_tokens - generated.size();
        const std::size_t s_target = model_->kv_seq_len();
        const std::size_t kv_room  = (opts_.max_seq_len > s_target + 1) ? (opts_.max_seq_len - s_target - 1) : 0;
        const std::size_t max_k    = std::min({spec.draft_k, rem - 1, kv_room});

        std::vector<std::size_t> draft;
        if (max_k > 0) {
            if (use_draft_model) {
                draft.reserve(max_k);
                Result<std::size_t> d_tok = std::size_t{0};
                if (pending_draft.size() == 1) {
                    d_tok = draft_model_->decode_next(pending_draft[0], greedy_sp, *planner_, *pool_);
                } else {
                    d_tok = draft_model_->prefill(pending_draft, greedy_sp, *planner_, *pool_);
                }
                if (!d_tok) return std::unexpected(d_tok.error());
                draft.push_back(*d_tok);

                for (std::size_t j = 1; j < max_k; ++j) {
                    if (model_->is_eos(draft.back())) break;
                    auto nxt_d = draft_model_->decode_next(draft.back(), greedy_sp, *planner_, *pool_);
                    if (!nxt_d) return std::unexpected(nxt_d.error());
                    draft.push_back(*nxt_d);
                }
            } else {
                draft = draft_ngram_lookup(history, max_k);
            }
        }

        // Fast fallback when no draft tokens were proposed (e.g., last token or n-gram miss)
        if (draft.empty()) {
            auto nxt = model_->decode_next(cur_tok, sampling, *planner_, *pool_);
            if (!nxt) return std::unexpected(nxt.error());
            if (use_draft_model) {
                // Keep draft KV synced if we stepped single-token before finishing
                if (generated.size() + 1 < max_new_tokens && !model_->is_eos(*nxt)) {
                    if (pending_draft.size() == 1) {
                        (void)draft_model_->decode_next(pending_draft[0], greedy_sp, *planner_, *pool_);
                    } else {
                        (void)draft_model_->prefill(pending_draft, greedy_sp, *planner_, *pool_);
                    }
                }
            }
            cur_tok = *nxt;
            generated.push_back(cur_tok);
            history.push_back(cur_tok);
            pending_draft = {cur_tok};
            if (on_token) on_token(cur_tok);
            continue;
        }

        // Verify [cur_tok, draft_0, ..., draft_{k-1}] in ONE M = k + 1 GEMM forward pass!
        const std::size_t k_actual = draft.size();
        total_proposed += k_actual;
        ++verify_steps;

        std::vector<std::size_t> verify_in;
        verify_in.reserve(k_actual + 1);
        verify_in.push_back(cur_tok);
        verify_in.insert(verify_in.end(), draft.begin(), draft.end());

        auto preds = model_->forward_verify_batch(verify_in, sampling, *planner_, *pool_);
        if (!preds) return std::unexpected(preds.error());

        std::size_t accepted = 0;
        bool stopped = false;
        for (std::size_t j = 0; j < k_actual; ++j) {
            std::size_t p_tok = (*preds)[j];
            generated.push_back(p_tok);
            history.push_back(p_tok);
            if (on_token) on_token(p_tok);

            if (p_tok == draft[j]) {
                ++accepted;
                ++total_accepted;
            } else {
                cur_tok = p_tok;
                stopped = (generated.size() >= max_new_tokens || model_->is_eos(cur_tok));
                break;
            }
            if (generated.size() >= max_new_tokens || model_->is_eos(p_tok)) {
                cur_tok = p_tok;
                stopped = true;
                break;
            }
        }

        if (stopped) break;

        if (accepted == k_actual) {
            // 100% draft match -> emit free bonus token (*preds)[k_actual]!
            std::size_t bonus = (*preds)[k_actual];
            cur_tok = bonus;
            generated.push_back(bonus);
            history.push_back(bonus);
            if (on_token) on_token(bonus);
            // Target KV is already at s_target + k_actual + 1; draft KV is at s_target + k_actual
            pending_draft = {draft[k_actual - 1], bonus};
        } else {
            // Rewind both target and draft KV caches to exact accepted prefix!
            const std::size_t valid_kv = s_target + accepted + 1;
            model_->rewind(valid_kv);
            if (use_draft_model) {
                draft_model_->rewind(valid_kv);
            }
            pending_draft = {cur_tok};
        }
    }
    auto d1 = clock::now();

    if (out_stats) {
        out_stats->prompt_tokens    = prompt_tokens.size();
        out_stats->generated_tokens = generated.size();
        out_stats->draft_proposed   = total_proposed;
        out_stats->draft_accepted   = total_accepted;
        out_stats->verify_steps     = verify_steps;
        out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_stats->decode_ms  = std::chrono::duration<double, std::milli>(d1 - d0).count();
    }
    return generated;
}

Result<aligned_vector<float>> KaiRuntime::forward_logits(std::span<const std::size_t> tokens) {
    if (!model_) return fail(ErrorCode::NotInitialized, "No model loaded");
    return model_->forward_logits(tokens, *planner_, *pool_);
}

void KaiRuntime::reset() noexcept {
    if (model_) model_->reset();
    if (draft_model_) draft_model_->reset();
}

} // namespace kai

// ============================================================================
// C ABI Implementation
// ============================================================================
struct kai_runtime_handle {
    std::unique_ptr<kai::KaiRuntime> rt;
    std::string last_error;
};

extern "C" {

kai_runtime_t* kai_create(const char* hw_profile_json_path, size_t max_seq_len) {
    auto* h = new kai_runtime_handle();
    kai::RuntimeOptions opts;
    if (hw_profile_json_path && hw_profile_json_path[0] != '\0') {
        opts.hw_profile_path = hw_profile_json_path;
    }
    opts.max_seq_len = max_seq_len > 0 ? max_seq_len : 2048;
    h->rt = std::make_unique<kai::KaiRuntime>(opts);
    return h;
}

void kai_destroy(kai_runtime_t* h) {
    delete h;
}

int kai_load_model(kai_runtime_t* h, const char* model_dir) {
    if (!h || !model_dir) return -1;
    auto st = h->rt->load_model(model_dir);
    if (!st) { h->last_error = st.error().message; return -1; }
    return 0;
}

int kai_load_draft_model(kai_runtime_t* h, const char* draft_model_path) {
    if (!h || !draft_model_path) return -1;
    auto st = h->rt->load_draft_model(draft_model_path);
    if (!st) { h->last_error = st.error().message; return -1; }
    return 0;
}

int64_t kai_prefill(kai_runtime_t* h, const uint64_t* tokens, size_t num_tokens, float temperature) {
    if (!h || !tokens || num_tokens == 0) return -1;
    std::vector<std::size_t> toks(tokens, tokens + num_tokens);
    kai::SamplingParams sp;
    sp.temperature = temperature;
    auto res = h->rt->prefill(toks, sp);
    if (!res) { h->last_error = res.error().message; return -1; }
    return static_cast<int64_t>(*res);
}

int64_t kai_decode_next(kai_runtime_t* h, uint64_t token_id, float temperature) {
    if (!h) return -1;
    kai::SamplingParams sp;
    sp.temperature = temperature;
    auto res = h->rt->decode_next(static_cast<std::size_t>(token_id), sp);
    if (!res) { h->last_error = res.error().message; return -1; }
    return static_cast<int64_t>(*res);
}

void kai_reset(kai_runtime_t* h) {
    if (h) h->rt->reset();
}

int kai_is_eos(kai_runtime_t* h, uint64_t token_id) {
    if (!h || !h->rt->model()) return 0;
    return h->rt->model()->is_eos(static_cast<std::size_t>(token_id)) ? 1 : 0;
}

const char* kai_last_error(kai_runtime_t* h) {
    return h ? h->last_error.c_str() : "null handle";
}

} // extern "C"

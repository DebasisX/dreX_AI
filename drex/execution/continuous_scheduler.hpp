#pragma once

#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/execution/paged_kv_cache.hpp"
#include "drex/execution/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace drex {

// ============================================================================
// ContinuousBatchScheduler — Iteration-Level Server Scheduler + Paged KV Pool
//
// Admits queued inference requests dynamically up to `max_batch_size`, manages
// physical KV blocks via `PagedKVCache`, drives batched prefill & decode on
// `DrexRuntime`, streams UTF-8 token deltas to clients in real time, and
// publishes live Prometheus-ready throughput & heterogeneous telemetry metrics.
// ============================================================================
class ContinuousBatchScheduler {
public:
    using DeltaCallback = std::function<void(
        std::string_view text_delta,
        bool finished,
        std::string_view finish_reason,
        std::size_t prompt_tokens,
        std::size_t completion_tokens)>;

    struct GenerationRequest {
        std::uint64_t            id = 0;
        std::vector<std::size_t> prompt_tokens;
        std::size_t              max_new_tokens = 256;
        SamplingParams           sampling{};
        DeltaCallback            on_delta;
    };

    struct SchedulerMetrics {
        std::size_t   active_requests       = 0;
        std::size_t   queued_requests       = 0;
        std::uint64_t completed_requests    = 0;
        std::size_t   kv_blocks_used        = 0;
        std::size_t   kv_blocks_total       = 0;
        std::uint64_t total_prompt_tokens   = 0;
        std::uint64_t total_gen_tokens      = 0;
        double        last_prefill_tps      = 0.0;
        double        last_decode_tps       = 0.0;
        std::uint64_t last_gpu_ops          = 0;
        std::uint64_t last_total_ops        = 0;
        double        last_gpu_row_pct      = 0.0;
        std::string   placement_summary;
    };

    ContinuousBatchScheduler(DrexRuntime* runtime,
                             const BpeTokenizer* tokenizer,
                             std::size_t max_active_seqs = 8,
                             std::size_t max_seq_len = 2048,
                             std::size_t num_kv_blocks = 1024,
                             std::size_t kv_block_size = 16)
        : runtime_(runtime),
          tokenizer_(tokenizer),
          max_active_seqs_(std::max<std::size_t>(1, max_active_seqs)),
          max_seq_len_(std::max<std::size_t>(64, max_seq_len)),
          paged_kv_(
              (runtime && runtime->model()) ? runtime->model()->config().num_hidden_layers : 1,
              (runtime && runtime->model()) ? runtime->model()->config().num_key_value_heads : 1,
              (runtime && runtime->model()) ? runtime->model()->config().head_dim : 64,
              (!runtime || !runtime->model() || runtime->model()->supports_paged_attention()) ? num_kv_blocks : 0,
              kv_block_size) {}

    ~ContinuousBatchScheduler() { stop(); }

    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_) return;
        stop_flag_ = false;
        running_   = true;
        worker_    = std::thread([this]() { worker_loop(); });
    }

    void stop() {
        std::vector<GenerationRequest> queued_cancelled;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            stop_flag_ = true;
            while (!queue_.empty()) {
                queued_cancelled.push_back(std::move(queue_.front()));
                queue_.pop_front();
                ++completed_requests_;
            }
        }
        for (auto& q : queued_cancelled) {
            if (q.on_delta) q.on_delta("", true, "cancelled", q.prompt_tokens.size(), 0);
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        running_ = false;
    }

    std::uint64_t submit(GenerationRequest req) {
        std::uint64_t rid = next_id_.fetch_add(1, std::memory_order_relaxed);
        req.id = rid;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(req));
        }
        cv_.notify_one();
        return rid;
    }

    struct SyncResult {
        std::string text;
        std::string finish_reason = "stop";
        std::size_t prompt_tokens = 0;
        std::size_t completion_tokens = 0;
    };

    SyncResult submit_and_wait(std::vector<std::size_t> prompt_tokens,
                               std::size_t max_new_tokens,
                               const SamplingParams& sampling)
    {
        SyncResult res;
        res.prompt_tokens = prompt_tokens.size();
        std::mutex done_mu;
        std::condition_variable done_cv;
        bool done = false;

        GenerationRequest req;
        req.prompt_tokens  = std::move(prompt_tokens);
        req.max_new_tokens = max_new_tokens;
        req.sampling       = sampling;
        req.on_delta = [&](std::string_view piece, bool finished, std::string_view reason,
                           std::size_t ptoks, std::size_t ctoks) {
            std::lock_guard<std::mutex> lk(done_mu);
            res.text.append(piece);
            if (finished) {
                res.finish_reason     = std::string(reason);
                res.prompt_tokens     = ptoks;
                res.completion_tokens = ctoks;
                done = true;
                done_cv.notify_one();
            }
        };
        submit(std::move(req));
        std::unique_lock<std::mutex> lk(done_mu);
        done_cv.wait(lk, [&]() { return done; });
        return res;
    }

    SchedulerMetrics metrics() const {
        std::lock_guard<std::mutex> lk(mu_);
        SchedulerMetrics m;
        m.active_requests     = active_requests_;
        m.queued_requests     = queue_.size();
        m.completed_requests  = completed_requests_;
        m.kv_blocks_used      = paged_kv_.used_blocks();
        m.kv_blocks_total     = paged_kv_.total_blocks();
        m.total_prompt_tokens = total_prompt_tokens_;
        m.total_gen_tokens    = total_gen_tokens_;
        m.last_prefill_tps    = last_prefill_tps_;
        m.last_decode_tps     = last_decode_tps_;
        if (runtime_ && runtime_->hetero_planner()) {
            m.last_gpu_ops     = runtime_->hetero_planner()->gpu_ops();
            m.last_total_ops   = runtime_->hetero_planner()->total_ops();
            m.last_gpu_row_pct = runtime_->hetero_planner()->gpu_row_pct();
        }
        if (runtime_) m.placement_summary = runtime_->placement_summary();
        return m;
    }

private:
    void worker_loop() {
        const bool can_paged = (runtime_ && runtime_->model() && runtime_->model()->supports_paged_attention() &&
                                paged_kv_.total_blocks() > 0 && tokenizer_ != nullptr);
        if (can_paged) {
            paged_worker_loop();
            return;
        }
        while (true) {
            std::vector<GenerationRequest> cohort;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_flag_ || !queue_.empty(); });
                if (stop_flag_) break;

                const std::size_t cap = (runtime_ && runtime_->model())
                    ? std::min(max_active_seqs_, std::max<std::size_t>(1, runtime_->model()->batch_size()))
                    : 1;
                // prefill_batch / decode_batch take one set of sampling settings for the whole group
                while (!queue_.empty() && cohort.size() < cap &&
                       (cohort.empty() || queue_.front().sampling == cohort[0].sampling)) {
                    cohort.push_back(std::move(queue_.front()));
                    queue_.pop_front();
                }
                active_requests_ = cohort.size();
            }

            if (cohort.size() == 1) {
                execute_single(cohort[0]);
            } else if (!cohort.empty()) {
                execute_batch(cohort);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                active_requests_ = 0;
            }
        }
    }

    void paged_worker_loop() {
        struct ActiveSeq {
            GenerationRequest req;
            std::vector<std::size_t> prompt;
            std::size_t max_new = 0;
            std::size_t past_len = 0;
            std::size_t pending_tok = 0;
            bool is_prefill = true;
            std::size_t gen_cnt = 0;
            BpeTokenizer::StreamDecoder decoder;
        };
        struct PendingNotice {
            GenerationRequest req;
            std::string text;
            std::string reason;
            std::size_t prompt_toks = 0;
            std::size_t gen_toks    = 0;
        };

        std::vector<ActiveSeq> active;
        const std::size_t bsize = std::max<std::size_t>(1, paged_kv_.block_size());

        while (true) {
            std::vector<std::size_t> tokens_packed;
            std::vector<std::uint64_t> seq_ids;
            std::vector<std::size_t> seq_lens, past_lens;
            std::vector<bool> step_is_prefill;
            std::vector<PendingNotice> notices;
            PagedKVCache::PagedBatchView view;
            std::vector<SamplingParams> step_sampling;   // one per sequence
            bool should_break = false;

            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_flag_ || !queue_.empty() || !active.empty(); });
                if (stop_flag_) {
                    for (auto& s : active) {
                        paged_kv_.free_sequence(s.req.id);
                        ++completed_requests_;
                        notices.push_back({std::move(s.req), s.decoder.flush(), "cancelled", s.prompt.size(), s.gen_cnt});
                    }
                    active.clear();
                    while (!queue_.empty()) {
                        auto qreq = std::move(queue_.front());
                        queue_.pop_front();
                        ++completed_requests_;
                        const std::size_t pt = qreq.prompt_tokens.size();
                        notices.push_back({std::move(qreq), "", "cancelled", pt, 0});
                    }
                    active_requests_ = 0;
                    should_break = true;
                } else {
                    while (!queue_.empty() && active.size() < max_active_seqs_) {
                        // The device holding the running sequences cannot sample: let them finish first
                        if (!active.empty() && !queue_.front().sampling.is_plain_greedy() && runtime_->model()->paged_batch_is_greedy_only()) break;
                        GenerationRequest qreq = std::move(queue_.front());
                        queue_.pop_front();

                        std::vector<std::size_t> prompt = qreq.prompt_tokens;
                        if (prompt.empty()) prompt.push_back(tokenizer_->eos_id());
                        if (prompt.size() + 8 >= max_seq_len_) {
                            const std::size_t keep = max_seq_len_ > 128 ? (max_seq_len_ - 128) : (max_seq_len_ / 2);
                            prompt.erase(prompt.begin(), prompt.end() - static_cast<std::ptrdiff_t>(keep));
                        }
                        const std::size_t req_blocks = (prompt.size() + bsize) / bsize;
                        if (req_blocks > paged_kv_.total_blocks()) {
                            ++completed_requests_;
                            const std::size_t pt = prompt.size();
                            notices.push_back({std::move(qreq), "", "error", pt, 0});
                            continue;
                        }
                        if (paged_kv_.free_blocks() < req_blocks && !active.empty()) {
                            queue_.push_front(std::move(qreq));
                            break;
                        }
                        if (!paged_kv_.allocate_sequence(qreq.id) ||
                            !paged_kv_.reserve_tokens(qreq.id, prompt.size())) {
                            paged_kv_.free_sequence(qreq.id);
                            ++completed_requests_;
                            const std::size_t pt = prompt.size();
                            notices.push_back({std::move(qreq), "", "error", pt, 0});
                            continue;
                        }

                        ActiveSeq slot;
                        slot.max_new = std::min(qreq.max_new_tokens, max_seq_len_ - prompt.size() - 1);
                        slot.req     = std::move(qreq);
                        slot.prompt  = std::move(prompt);
                        active.push_back(std::move(slot));
                    }

                    if (!active.empty()) {
                        for (std::size_t i = 0; i < active.size();) {
                            auto& s = active[i];
                            if (!s.is_prefill && !paged_kv_.append_token_slot(s.req.id)) {
                                std::string tail = s.decoder.flush();
                                paged_kv_.free_sequence(s.req.id);
                                ++completed_requests_;
                                notices.push_back({std::move(s.req), std::move(tail), "length", s.prompt.size(), s.gen_cnt});
                                active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
                                continue;
                            }
                            seq_ids.push_back(s.req.id);
                            step_sampling.push_back(s.req.sampling);
                            if (s.is_prefill) {
                                past_lens.push_back(0);
                                seq_lens.push_back(s.prompt.size());
                                tokens_packed.insert(tokens_packed.end(), s.prompt.begin(), s.prompt.end());
                                step_is_prefill.push_back(true);
                            } else {
                                past_lens.push_back(s.past_len);
                                seq_lens.push_back(1);
                                tokens_packed.push_back(s.pending_tok);
                                step_is_prefill.push_back(false);
                            }
                            ++i;
                        }
                    }
                    if (active.empty() || !paged_kv_.build_batch_view(seq_ids, seq_lens, past_lens, view)) {
                        active_requests_ = 0;
                    } else {
                        active_requests_ = active.size();
                    }
                }
            }

            for (auto& n : notices) {
                if (n.req.on_delta) n.req.on_delta(n.text, true, n.reason, n.prompt_toks, n.gen_toks);
            }
            if (should_break) break;
            if (active.empty() || view.seq_lens.empty()) continue;

            using clock = std::chrono::steady_clock;
            auto st0 = clock::now();
            auto res = runtime_->forward_paged_batch(
                tokens_packed, view.seq_lens, view.past_lens, view.block_tables,
                view.max_blocks_per_seq, paged_kv_, step_sampling);
            auto st1 = clock::now();
            const double step_sec = std::chrono::duration<double>(st1 - st0).count();

            if (!res || res->size() != active.size()) {
                std::vector<PendingNotice> err_notices;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (auto& s : active) {
                        paged_kv_.free_sequence(s.req.id);
                        ++completed_requests_;
                        err_notices.push_back({std::move(s.req), "", "error", s.prompt.size(), s.gen_cnt});
                    }
                    active.clear();
                    active_requests_ = 0;
                }
                for (auto& n : err_notices) {
                    if (n.req.on_delta) n.req.on_delta(n.text, true, n.reason, n.prompt_toks, n.gen_toks);
                }
                continue;
            }

            std::vector<ActiveSeq> next_active;
            next_active.reserve(active.size());
            std::size_t step_prefill_toks = 0, step_dec_toks = 0;

            for (std::size_t i = 0; i < active.size(); ++i) {
                auto& s = active[i];
                const std::size_t tok = (*res)[i];
                s.past_len += view.seq_lens[i];
                if (step_is_prefill[i]) {
                    step_prefill_toks += view.seq_lens[i];
                } else {
                    ++step_dec_toks;
                }
                s.is_prefill = false;

                if (s.max_new == 0) {
                    std::string tail = s.decoder.flush();
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        paged_kv_.free_sequence(s.req.id);
                        ++completed_requests_;
                        total_prompt_tokens_ += s.prompt.size();
                    }
                    if (s.req.on_delta) s.req.on_delta(tail, true, "length", s.prompt.size(), 0);
                    continue;
                }
                if (tokenizer_->is_stop_token(tok) || runtime_->model()->is_eos(tok)) {
                    std::string tail = s.decoder.flush();
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        paged_kv_.free_sequence(s.req.id);
                        ++completed_requests_;
                        total_prompt_tokens_ += s.prompt.size();
                        total_gen_tokens_    += s.gen_cnt;
                    }
                    if (s.req.on_delta) s.req.on_delta(tail, true, "stop", s.prompt.size(), s.gen_cnt);
                    continue;
                }

                ++s.gen_cnt;
                std::string piece = s.decoder.push(*tokenizer_, tok);
                const bool reached_end = (s.gen_cnt >= s.max_new) || (s.past_len + 1 >= max_seq_len_);
                if (reached_end) {
                    piece += s.decoder.flush();
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        paged_kv_.free_sequence(s.req.id);
                        ++completed_requests_;
                        total_prompt_tokens_ += s.prompt.size();
                        total_gen_tokens_    += s.gen_cnt;
                    }
                    if (s.req.on_delta) s.req.on_delta(piece, true, "length", s.prompt.size(), s.gen_cnt);
                } else {
                    if (!piece.empty() && s.req.on_delta) {
                        s.req.on_delta(piece, false, "", s.prompt.size(), s.gen_cnt);
                    }
                    s.pending_tok = tok;
                    next_active.push_back(std::move(s));
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (step_sec > 0.0) {
                    if (step_prefill_toks > 0 && step_dec_toks == 0) {
                        last_prefill_tps_ = static_cast<double>(step_prefill_toks) / step_sec;
                    } else if (step_dec_toks > 0 && step_prefill_toks == 0) {
                        last_decode_tps_ = static_cast<double>(step_dec_toks) / step_sec;
                    }
                }
                active_requests_ = next_active.size();
            }
            active = std::move(next_active);
        }
    }

    void execute_single(const GenerationRequest& req) {
        if (!runtime_ || !runtime_->model() || !tokenizer_) {
            if (req.on_delta) req.on_delta("", true, "error", req.prompt_tokens.size(), 0);
            std::lock_guard<std::mutex> lk(mu_);
            ++completed_requests_;
            return;
        }

        std::vector<std::size_t> prompt = req.prompt_tokens;
        if (prompt.empty()) {
            if (req.on_delta) req.on_delta("", true, "stop", 0, 0);
            std::lock_guard<std::mutex> lk(mu_);
            ++completed_requests_;
            return;
        }
        if (prompt.size() + 8 >= max_seq_len_) {
            const std::size_t keep = max_seq_len_ > 128 ? (max_seq_len_ - 128) : (max_seq_len_ / 2);
            prompt.erase(prompt.begin(), prompt.end() - static_cast<std::ptrdiff_t>(keep));
        }
        const std::size_t avail = max_seq_len_ - prompt.size() - 1;
        const std::size_t max_new = std::min(req.max_new_tokens, avail);

        {
            std::lock_guard<std::mutex> lk(mu_);
            (void)paged_kv_.allocate_sequence(req.id);
            (void)paged_kv_.reserve_tokens(req.id, prompt.size());
        }

        using clock = std::chrono::steady_clock;
        runtime_->reset();
        auto t0 = clock::now();
        auto first = runtime_->prefill(prompt, req.sampling);
        auto t1 = clock::now();
        if (!first) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                paged_kv_.free_sequence(req.id);
                ++completed_requests_;
            }
            if (req.on_delta) req.on_delta("", true, "error", prompt.size(), 0);
            return;
        }

        const double pre_sec = std::chrono::duration<double>(t1 - t0).count();
        std::size_t tok = *first;
        std::size_t gen_cnt = 0;
        std::string finish_reason = "length";
        BpeTokenizer::StreamDecoder decoder;

        auto d0 = clock::now();
        if (tokenizer_->is_stop_token(tok) || runtime_->model()->is_eos(tok)) {
            finish_reason = "stop";
        } else if (max_new > 0) {
            ++gen_cnt;
            {
                std::lock_guard<std::mutex> lk(mu_);
                (void)paged_kv_.append_token_slot(req.id);
            }
            std::string piece = decoder.push(*tokenizer_, tok);
            if (!piece.empty() && req.on_delta) {
                req.on_delta(piece, false, "", prompt.size(), gen_cnt);
            }
            for (std::size_t step = 1; step < max_new; ++step) {
                auto nxt = runtime_->decode_next(tok, req.sampling);
                if (!nxt) { finish_reason = "error"; break; }
                tok = *nxt;
                if (tokenizer_->is_stop_token(tok) || runtime_->model()->is_eos(tok)) {
                    finish_reason = "stop";
                    break;
                }
                ++gen_cnt;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    (void)paged_kv_.append_token_slot(req.id);
                }
                std::string p = decoder.push(*tokenizer_, tok);
                if (!p.empty() && req.on_delta) {
                    req.on_delta(p, false, "", prompt.size(), gen_cnt);
                }
            }
        }
        auto d1 = clock::now();
        const double dec_sec = std::chrono::duration<double>(d1 - d0).count();
        std::string tail = decoder.flush();

        {
            std::lock_guard<std::mutex> lk(mu_);
            paged_kv_.free_sequence(req.id);
            ++completed_requests_;
            total_prompt_tokens_ += prompt.size();
            total_gen_tokens_    += gen_cnt;
            if (pre_sec > 0.0) last_prefill_tps_ = static_cast<double>(prompt.size()) / pre_sec;
            if (dec_sec > 0.0 && gen_cnt > 1) last_decode_tps_ = static_cast<double>(gen_cnt - 1) / dec_sec;
        }
        if (req.on_delta) req.on_delta(tail, true, finish_reason, prompt.size(), gen_cnt);
    }

    void execute_batch(std::vector<GenerationRequest>& cohort) {
        if (!runtime_ || !runtime_->model() || !tokenizer_) {
            for (const auto& r : cohort) {
                if (r.on_delta) r.on_delta("", true, "error", r.prompt_tokens.size(), 0);
            }
            std::lock_guard<std::mutex> lk(mu_);
            completed_requests_ += cohort.size();
            return;
        }

        const std::size_t B = cohort.size();
        std::vector<std::vector<std::size_t>> prompts(B);
        std::vector<std::span<const std::size_t>> spans(B);
        std::vector<std::size_t> slot_max_new(B, 0);
        std::size_t max_new = 0, prompt_sum = 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            for (std::size_t b = 0; b < B; ++b) {
                prompts[b] = cohort[b].prompt_tokens;
                if (prompts[b].empty()) prompts[b].push_back(tokenizer_->eos_id());
                if (prompts[b].size() + 8 >= max_seq_len_) {
                    const std::size_t keep = max_seq_len_ > 128 ? (max_seq_len_ - 128) : (max_seq_len_ / 2);
                    prompts[b].erase(prompts[b].begin(), prompts[b].end() - static_cast<std::ptrdiff_t>(keep));
                }
                spans[b] = prompts[b];
                prompt_sum += prompts[b].size();
                slot_max_new[b] = std::min(cohort[b].max_new_tokens, max_seq_len_ - prompts[b].size() - 1);
                max_new = std::max(max_new, slot_max_new[b]);
                (void)paged_kv_.allocate_sequence(cohort[b].id);
                (void)paged_kv_.reserve_tokens(cohort[b].id, prompts[b].size());
            }
        }

        using clock = std::chrono::steady_clock;
        runtime_->reset();
        auto t0 = clock::now();
        auto first = runtime_->prefill_batch(spans, cohort[0].sampling);
        auto t1 = clock::now();
        if (!first || first->size() != B) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (std::size_t b = 0; b < B; ++b) {
                    paged_kv_.free_sequence(cohort[b].id);
                    ++completed_requests_;
                }
            }
            for (std::size_t b = 0; b < B; ++b) {
                if (cohort[b].on_delta) cohort[b].on_delta("", true, "error", prompts[b].size(), 0);
            }
            return;
        }

        const double pre_sec = std::chrono::duration<double>(t1 - t0).count();
        std::vector<std::size_t> cur = *first;
        std::vector<bool> done(B, false);
        std::vector<std::size_t> gen_cnt(B, 0);
        std::vector<std::string> reasons(B, "length");
        std::vector<BpeTokenizer::StreamDecoder> decoders(B);

        auto finish_slot = [&](std::size_t b, std::string_view reason) {
            if (done[b]) return;
            done[b] = true;
            reasons[b] = std::string(reason);
            std::string tail = decoders[b].flush();
            {
                std::lock_guard<std::mutex> lk(mu_);
                paged_kv_.free_sequence(cohort[b].id);
                ++completed_requests_;
                if (active_requests_ > 0) --active_requests_;
            }
            if (cohort[b].on_delta) cohort[b].on_delta(tail, true, reasons[b], prompts[b].size(), gen_cnt[b]);
        };

        for (std::size_t b = 0; b < B; ++b) {
            if (slot_max_new[b] == 0) {
                finish_slot(b, "length");
            } else if (tokenizer_->is_stop_token(cur[b]) || runtime_->model()->is_eos(cur[b])) {
                finish_slot(b, "stop");
            } else {
                gen_cnt[b] = 1;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    (void)paged_kv_.append_token_slot(cohort[b].id);
                }
                std::string piece = decoders[b].push(*tokenizer_, cur[b]);
                if (!piece.empty() && cohort[b].on_delta) {
                    cohort[b].on_delta(piece, false, "", prompts[b].size(), gen_cnt[b]);
                }
                if (gen_cnt[b] >= slot_max_new[b]) finish_slot(b, "length");
            }
        }

        std::size_t total_gen = 0;
        for (std::size_t b = 0; b < B; ++b) total_gen += gen_cnt[b];

        auto d0 = clock::now();
        for (std::size_t step = 1; step < max_new; ++step) {
            bool any_active = false;
            for (std::size_t b = 0; b < B; ++b) if (!done[b]) { any_active = true; break; }
            if (!any_active) break;

            auto nxt = runtime_->decode_batch(cur, cohort[0].sampling);
            if (!nxt || nxt->size() != B) {
                for (std::size_t b = 0; b < B; ++b) finish_slot(b, "error");
                break;
            }
            for (std::size_t b = 0; b < B; ++b) {
                if (done[b]) continue;
                cur[b] = (*nxt)[b];
                if (tokenizer_->is_stop_token(cur[b]) || runtime_->model()->is_eos(cur[b])) {
                    finish_slot(b, "stop");
                    continue;
                }
                ++gen_cnt[b];
                ++total_gen;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    (void)paged_kv_.append_token_slot(cohort[b].id);
                }
                std::string piece = decoders[b].push(*tokenizer_, cur[b]);
                if (!piece.empty() && cohort[b].on_delta) {
                    cohort[b].on_delta(piece, false, "", prompts[b].size(), gen_cnt[b]);
                }
                if (gen_cnt[b] >= slot_max_new[b]) {
                    finish_slot(b, "length");
                }
            }
        }
        auto d1 = clock::now();
        for (std::size_t b = 0; b < B; ++b) finish_slot(b, reasons[b]);

        const double dec_sec = std::chrono::duration<double>(d1 - d0).count();
        std::lock_guard<std::mutex> lk(mu_);
        total_prompt_tokens_ += prompt_sum;
        total_gen_tokens_    += total_gen;
        if (pre_sec > 0.0) last_prefill_tps_ = static_cast<double>(prompt_sum) / pre_sec;
        if (dec_sec > 0.0 && total_gen > B) last_decode_tps_ = static_cast<double>(total_gen - B) / dec_sec;
    }

    DrexRuntime*                  runtime_   = nullptr;
    const BpeTokenizer*           tokenizer_ = nullptr;
    std::size_t                   max_active_seqs_ = 8;
    std::size_t                   max_seq_len_     = 2048;
    mutable std::mutex            mu_;
    std::condition_variable       cv_;
    std::deque<GenerationRequest> queue_;
    PagedKVCache                  paged_kv_;
    std::thread                   worker_;
    bool                          running_   = false;
    bool                          stop_flag_ = false;
    std::atomic<std::uint64_t>    next_id_{1};
    std::size_t                   active_requests_    = 0;
    std::uint64_t                 completed_requests_ = 0;
    std::uint64_t                 total_prompt_tokens_ = 0;
    std::uint64_t                 total_gen_tokens_    = 0;
    double                        last_prefill_tps_   = 0.0;
    double                        last_decode_tps_    = 0.0;
};

} // namespace drex

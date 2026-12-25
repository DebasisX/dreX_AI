#pragma once

#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/execution/paged_kv_cache.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/execution/speculation.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace drex {

struct ServingOptions {
    double prompt_step_ms = 200.0; // about how long running requests wait for a piece of another prompt; up to 4 times that
                                       // when more requests wait for their first token than are running
    bool   prefix_cache   = true;  // keep computed prompts for requests that start the same way
    bool   speculate      = true;  // check guesses from earlier text next to the running sequences when it pays off
    bool   device_slots   = true;  // give every running sequence its own part of device memory instead of pages
    bool   rehearse       = true;  // on a device with slots, start() runs hidden requests, so that no client waits for a kernel to be chosen
};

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
        bool                     ignore_eos = false;  // go on after the end of the text up to max_new_tokens (benchmarks)
    };

    struct SchedulerMetrics {
        std::size_t   active_requests       = 0;
        std::size_t   queued_requests       = 0;
        std::uint64_t completed_requests    = 0;
        std::size_t   kv_blocks_used        = 0;
        std::size_t   kv_blocks_total       = 0;
        std::uint64_t total_prompt_tokens   = 0;
        std::uint64_t total_gen_tokens      = 0;
        std::uint64_t reused_prompt_tokens  = 0;   // taken from the prefix cache
        std::uint64_t paused_requests       = 0;   // times a request had to make room and was computed again
        std::uint64_t guessed_tokens        = 0;   // speculative decoding: guesses checked, and how many were right
        std::uint64_t right_guesses         = 0;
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
                             std::size_t kv_block_size = 16,
                             ServingOptions options = {})
        : runtime_(runtime),
          tokenizer_(tokenizer),
          max_active_seqs_(std::max<std::size_t>(1, max_active_seqs)),
          max_seq_len_(std::max<std::size_t>(64, max_seq_len)),
          paged_kv_(
              (runtime && runtime->model()) ? runtime->model()->config().num_hidden_layers : 1,
              (runtime && runtime->model()) ? runtime->model()->config().num_key_value_heads : 1,
              (runtime && runtime->model()) ? runtime->model()->config().head_dim : 64,
              (!runtime || !runtime->model() || runtime->model()->supports_paged_attention()) ? num_kv_blocks : 0,
              kv_block_size, /*defer_storage=*/true),
          options_(options),
          prompt_step_ms_(std::max(1.0, options.prompt_step_ms)) {}

    ~ContinuousBatchScheduler() { stop(); }

    // Returns when the first request can be served at full speed
    void start() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (running_) return;
            // Up to gigabytes, and the system hands them out page by page: not while the first client waits
            if (runtime_ && runtime_->prepares() && runtime_->model() && runtime_->serves_on_cpu()) paged_kv_.allocate_storage();
            stop_flag_ = false;
            running_   = true;
            worker_    = std::thread([this]() { worker_loop(); });
        }
        if (options_.rehearse) rehearse();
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
                               const SamplingParams& sampling,
                               bool ignore_eos = false)
    {
        SyncResult res;
        res.prompt_tokens = prompt_tokens.size();
        std::mutex done_mu;
        std::condition_variable done_cv;
        bool done = false;

        GenerationRequest req;
        req.ignore_eos     = ignore_eos;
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
        const std::size_t block = std::max<std::size_t>(1, paged_kv_.block_size());
        m.kv_blocks_used      = slots_.empty() ? paged_kv_.used_blocks()  : (slot_tokens_ + block - 1) / block;
        m.kv_blocks_total     = slots_.empty() ? paged_kv_.total_blocks() : slots_.size() * max_seq_len_ / block;
        m.total_prompt_tokens = total_prompt_tokens_;
        m.total_gen_tokens    = total_gen_tokens_;
        m.reused_prompt_tokens = reused_tokens_;
        m.paused_requests      = paused_requests_;
        m.guessed_tokens       = guessed_tokens_;
        m.right_guesses        = right_guesses_;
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
    // A device chooses its kernels and records its command lists for every number of rows when it first meets it. Requests that nobody
    // sees go through the same queue as real ones, 1, 2, 4, ... at a time, greedy and sampled; then their traces are removed.
    void rehearse() {
        if (!runtime_ || !runtime_->prepares() || !tokenizer_ || !options_.device_slots || !runtime_->model() || runtime_->serves_on_cpu()) return;
        const std::size_t vocab = runtime_->vocab_size(), len = std::min<std::size_t>(128, max_seq_len_ / 4);
        if (vocab < 2) return;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t n = 1;; n = std::min(2 * n, max_active_seqs_)) {
            for (const float temperature : {0.0f, 1.0f}) {
                std::mutex mu;
                std::condition_variable cv;
                std::size_t left = n;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (std::size_t c = 0; c < n; ++c) {
                        GenerationRequest r;
                        r.id = next_id_.fetch_add(1, std::memory_order_relaxed);
                        for (std::size_t i = 0; i < len; ++i) r.prompt_tokens.push_back(((c * len + i) * 7919 + 1) % vocab);
                        r.max_new_tokens       = 6;
                        r.sampling.temperature = temperature;
                        r.on_delta = [&](std::string_view, bool finished, std::string_view, std::size_t, std::size_t) {
                            if (!finished) return;
                            std::lock_guard<std::mutex> done(mu);
                            if (--left == 0) cv.notify_one();
                        };
                        queue_.push_back(std::move(r));
                    }
                }
                cv_.notify_one();
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return left == 0; });
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (n == max_active_seqs_ || s > 5.0) break;
        }
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait_for(lk, std::chrono::seconds(5), [&] { return active_requests_ == 0 && queue_.empty(); });
        for (Slot& s : slots_)
            if (!s.used) s.tokens.clear();
        step_cost_ = {};
        prompt_tokens_per_s_ = decode_step_s_ = last_prefill_tps_ = last_decode_tps_ = 0.0;
        completed_requests_ = total_prompt_tokens_ = total_gen_tokens_ = guessed_tokens_ = right_guesses_ = reused_tokens_ = paused_requests_ = 0;
        next_id_ = 1;
        runtime_->serving_is_ready();
    }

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

    static constexpr std::size_t kMinPiece = 32, kMaxPiece = 1024; // tokens of prompt per step
    static constexpr double kMaxShare = 4.0;                      // running requests never wait longer than this many prompt_step_ms

    struct ActiveSeq {
        GenerationRequest req;
        std::vector<std::size_t> prompt;       // tokens to compute before the next one is generated (after a pause: with the output so far)
        std::size_t prompt_tokens = 0;         // of the request, for reports
        std::size_t max_new = 0;
        std::size_t past_len = 0;              // tokens whose keys and values are in the cache
        std::size_t pending_tok = 0;           // generated, not yet fed to the model
        std::size_t gen_cnt = 0;
        std::vector<std::size_t> output;
        BpeTokenizer::StreamDecoder decoder;
        ServedSequence state;
        LookupDrafter lookup;
        std::vector<Guess> guesses;            // fed after pending_tok in this step
        bool prefilling() const noexcept { return past_len < prompt.size(); }
    };
    using ActiveList = std::vector<std::unique_ptr<ActiveSeq>>;

    // On a device with slots (IModel::reserve_slots) every running sequence owns one, with room for the longest sequence there can be:
    // nothing is paged and nobody is paused. The tokens stay known after the sequence is gone, for requests that start the same way.
    struct Slot {
        bool used = false;
        std::uint64_t left = 0;              // when its last sequence finished
        std::vector<std::size_t> tokens;     // their keys and values are in the slot
    };
    bool on_slots() const noexcept { return !slots_.empty(); }

    // Needs mu_
    void enter_slot(ActiveSeq& s) {
        const std::size_t limit = prefix_cache_ && s.prompt.size() >= 2 * kMinPiece ? s.prompt.size() - kMinPiece : 0;
        std::size_t from = 0, shared = 0, at = slots_.size();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const auto& have = slots_[i].tokens;
            const std::size_t n = std::min(limit, have.size());
            const std::size_t same = static_cast<std::size_t>(std::mismatch(have.begin(), have.begin() + static_cast<std::ptrdiff_t>(n), s.prompt.begin()).first - have.begin());
            if (same > shared || (same == shared && same > 0 && !slots_[i].used && slots_[from].used)) { shared = same; from = i; }
            if (!slots_[i].used && (at == slots_.size() || slots_[i].left < slots_[at].left)) at = i;
        }
        if (shared < kMinPiece) shared = 0;
        // Continue in the slot that has the prefix, unless its text goes on differently and there is a slot to spare for the copy
        const bool in_place = shared > 0 && !slots_[from].used && (from == at || slots_[from].tokens.size() < shared + shared / 2);
        if (in_place) at = from;
        else if (shared > 0 && from != at && !runtime_->copy_slot(from, at, shared)) shared = 0;
        Slot& slot = slots_[at];
        slot.used = true;
        slot.tokens.assign(s.prompt.begin(), s.prompt.begin() + static_cast<std::ptrdiff_t>(shared));
        s.state.slot = at;
        s.past_len   = shared;
        reused_tokens_ += shared;
    }
    void leave_slot(const ActiveSeq& s) {
        Slot& slot = slots_[s.state.slot];
        slot.used = false;
        slot.left = ++slot_clock_;
        slot_tokens_ -= std::min(slot_tokens_, s.past_len);
    }

    // One forward pass: sequences and how many tokens each one feeds
    struct Step {
        std::vector<ActiveSeq*> seqs;
        std::vector<std::size_t> lens;
        std::size_t prompt_tokens = 0, decode_tokens = 0;
        void add(ActiveSeq& s, std::size_t n) {
            seqs.push_back(&s);
            lens.push_back(n);
            (s.prefilling() ? prompt_tokens : decode_tokens) += n;
        }
    };

    static void notify(ActiveSeq& s, std::string_view text, bool finished, std::string_view reason) {
        if (s.req.on_delta) s.req.on_delta(text, finished, reason, s.prompt_tokens, s.gen_cnt);
    }

    // A sequence is over: give its blocks back and tell the client
    void finish(ActiveList& active, ActiveSeq* s, std::string text, std::string_view reason) {
        const auto it = std::find_if(active.begin(), active.end(), [s](const auto& p) { return p.get() == s; });
        std::unique_ptr<ActiveSeq> own = std::move(*it);
        active.erase(it);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (on_slots()) leave_slot(*own);
            else            paged_kv_.free_sequence(own->req.id);
            ++completed_requests_;
            if (reason != "error" && reason != "cancelled") { total_prompt_tokens_ += own->prompt_tokens; total_gen_tokens_ += own->gen_cnt; }
            active_requests_ = active.size();
        }
        text += own->decoder.flush();
        notify(*own, text, true, reason);
    }

    // Admit waiting requests while there is room: paused ones first, then in order of arrival. Needs mu_.
    void admit(ActiveList& active, std::deque<std::unique_ptr<ActiveSeq>>& paused, ActiveList& rejected) {
        const std::size_t bsize = std::max<std::size_t>(1, paged_kv_.block_size());
        while (active.size() < (on_slots() ? slots_.size() : max_active_seqs_) && (!paused.empty() || !queue_.empty())) {
            std::unique_ptr<ActiveSeq> s;
            const bool resumed = !paused.empty();
            if (resumed) {
                s = std::move(paused.front());
                paused.pop_front();
            } else {
                // The device holding the running sequences cannot sample: let them finish first
                if (!active.empty() && !queue_.front().sampling.is_plain_greedy() && runtime_->model()->paged_batch_is_greedy_only()) return;
                s = std::make_unique<ActiveSeq>();
                s->req = std::move(queue_.front());
                queue_.pop_front();
                s->prompt = s->req.prompt_tokens;
                if (s->prompt.empty()) s->prompt.push_back(tokenizer_->eos_id());
                if (s->prompt.size() + 8 >= max_seq_len_) {
                    const std::size_t keep = max_seq_len_ > 128 ? (max_seq_len_ - 128) : (max_seq_len_ / 2);
                    s->prompt.erase(s->prompt.begin(), s->prompt.end() - static_cast<std::ptrdiff_t>(keep));
                }
                s->prompt_tokens = s->prompt.size();
                s->max_new = std::min(s->req.max_new_tokens, max_seq_len_ - s->prompt.size() - 1);
                s->state.start(s->prompt, s->req.sampling.seed);
                if (speculate_) s->lookup.start(s->prompt);
            }
            if (on_slots()) {
                enter_slot(*s);
                active.push_back(std::move(s));
                continue;
            }
            const std::size_t blocks = s->prompt.size() / bsize + 1;
            if (blocks > paged_kv_.total_blocks()) { rejected.push_back(std::move(s)); continue; }
            // Leave the running sequences some blocks to grow into, or this one would soon be paused
            if (!active.empty() && paged_kv_.free_blocks() < blocks + 2 * active.size()) {
                if (resumed) paused.push_front(std::move(s));
                else         queue_.push_front(std::move(s->req));
                return;
            }
            bool ok = paged_kv_.allocate_sequence(s->req.id);
            if (ok && prefix_cache_ && s->prompt.size() >= 2 * kMinPiece) {
                s->past_len = paged_kv_.reuse_prefix(s->req.id, s->prompt, s->prompt.size() - kMinPiece);
                reused_tokens_ += s->past_len;
            }
            if (!ok || !paged_kv_.reserve_tokens(s->req.id, s->prompt.size() - s->past_len)) {
                paged_kv_.free_sequence(s->req.id);
                rejected.push_back(std::move(s));
                continue;
            }
            active.push_back(std::move(s));
        }
    }

    // A cache slot for the next token of every running sequence. When the cache is full, the sequence admitted last is paused:
    // its blocks go to the others and it is computed again later, output included. Needs mu_.
    void grow(ActiveList& active, std::deque<std::unique_ptr<ActiveSeq>>& paused, std::vector<ActiveSeq*>& full) {
        if (on_slots()) return;
        for (std::size_t i = 0; i < active.size(); ++i) {
            ActiveSeq& s = *active[i];
            if (s.prefilling()) continue;
            while (!paged_kv_.append_token_slot(s.req.id)) {
                if (active.size() == 1) { full.push_back(&s); break; } // nobody left to make room
                std::unique_ptr<ActiveSeq> last = std::move(active.back());
                active.pop_back();
                paged_kv_.free_sequence(last->req.id);
                if (!last->prefilling()) {
                    last->prompt.resize(last->prompt_tokens);
                    last->prompt.insert(last->prompt.end(), last->output.begin(), last->output.end());
                }
                last->past_len = 0;
                ++paused_requests_;
                const bool self = last.get() == &s;
                paused.push_front(std::move(last));
                if (self) return;
            }
        }
    }

    // A step of prompts only. When sequences are running, it may take prompt_step_ms_. If more requests wait for their first token
    // than run, those few wait longer instead: decode steps in between would each serve almost nobody. In any case the step takes
    // at least four times as long as a decode step, which is one pass over the weights: smaller pieces would mostly pay for that pass.
    // A piece is never shorter than kMinPiece, so that every piece runs on the kernels of the whole prompt.
    Step prompt_step(ActiveList& active, std::size_t running, std::size_t queued) {
        Step step;
        std::size_t budget = kMaxPiece;
        if (running > 0) {
            const double share = static_cast<double>(active.size() - running + queued) / static_cast<double>(running);
            const double wanted = std::max(prompt_step_ms_ / 1e3 * std::clamp(share, 1.0, kMaxShare), 4.0 * decode_step_s_);
            const double sec = std::min(wanted, kMaxShare * prompt_step_ms_ / 1e3);
            const double tokens = prompt_tokens_per_s_ > 0.0 ? prompt_tokens_per_s_ * sec : 4.0 * kMinPiece;
            budget = std::clamp(static_cast<std::size_t>(tokens) / 16 * 16, kMinPiece, kMaxPiece);
        }
        std::size_t kind = 0;
        for (const auto& p : active) {
            ActiveSeq& s = *p;
            if (!s.prefilling()) continue;
            const std::size_t left = s.prompt.size() - s.past_len, c = runtime_->prompt_class(s.prompt.size());
            if (step.seqs.empty()) kind = c;
            else if (c != kind) continue;
            const std::size_t n = left < budget + kMinPiece ? left : budget; // no short rest
            if (n < left && n < kMinPiece) break;
            step.add(s, n);
            budget -= std::min(budget, n);
            if (budget == 0) break;
        }
        return step;
    }

    // Guesses for the running sequences of a decode step: over all of them, those most likely to be right, as many as pay off
    void add_guesses(ActiveList& active, Step& step) {
        if (step.seqs.size() >= StepCost::kMaxRows) return;
        std::vector<double> right;
        for (ActiveSeq* s : step.seqs) {
            const std::size_t room = std::min(s->max_new - s->gen_cnt, max_seq_len_ - s->past_len - 1); // tokens it may still produce
            s->lookup.propose(room > 1 ? std::min({room - 1, kMaxGuesses, StepCost::kMaxRows - step.seqs.size()}) : 0, s->guesses);
            for (const Guess& g : s->guesses) right.push_back(g.right);
        }
        std::sort(right.begin(), right.end(), std::greater<>());
        std::size_t left = guesses_worth_checking(step_cost_, step.seqs.size(), right);
        const double least = left > 0 ? right[left - 1] : 2.0;
        std::lock_guard<std::mutex> lk(mu_);
        for (std::size_t i = 0; i < step.seqs.size(); ++i) {
            ActiveSeq& s = *step.seqs[i];
            std::size_t n = 0; // `right` falls along a sequence, so these are its first guesses
            while (n < s.guesses.size() && n < left && s.guesses[n].right >= least) ++n;
            // Guesses never take the last blocks: those are for the tokens of the running sequences
            if (n > 0 && !on_slots() && (paged_kv_.free_blocks() < n / paged_kv_.block_size() + 2 + 2 * active.size() || !paged_kv_.reserve_tokens(s.req.id, n))) n = 0;
            left -= n;
            s.guesses.resize(n);
            step.lens[i] += n;
        }
    }

    // Runs one step and hands out its tokens. False = the model failed; the sequences of the step are finished with an error.
    bool run(ActiveList& active, const Step& step) {
        std::vector<std::size_t> tokens, past;
        std::vector<std::uint64_t> ids;
        std::vector<SamplingParams> sampling;
        std::vector<ServedSequence*> states;
        for (std::size_t i = 0; i < step.seqs.size(); ++i) {
            ActiveSeq& s = *step.seqs[i];
            ids.push_back(s.req.id);
            past.push_back(s.past_len);
            sampling.push_back(s.req.sampling);
            if (s.prefilling()) {
                const auto from = s.prompt.begin() + static_cast<std::ptrdiff_t>(s.past_len);
                tokens.insert(tokens.end(), from, from + static_cast<std::ptrdiff_t>(step.lens[i]));
                s.state.prompt_rows = s.prompt.size();
                s.state.wants_token = s.past_len + step.lens[i] == s.prompt.size();
                s.state.guesses = 0;
            } else {
                tokens.push_back(s.pending_tok);
                s.state.guesses = step.lens[i] - 1;
                for (std::size_t j = 0; j < s.state.guesses; ++j) tokens.push_back(s.guesses[j].token);
                s.state.prompt_rows = 0;
                s.state.wants_token = true;
            }
            states.push_back(&s.state);
        }
        PagedKVCache::PagedBatchView view;
        bool ok = true;
        if (on_slots()) {
            view.seq_lens  = step.lens;
            view.past_lens = past;
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            ok = paged_kv_.build_batch_view(ids, step.lens, past, view);
        }
        std::vector<std::size_t> next;
        const auto t0 = std::chrono::steady_clock::now();
        if (ok) {
            auto r = runtime_->forward_paged_batch(tokens, view.seq_lens, view.past_lens, view.block_tables, view.max_blocks_per_seq,
                                                   paged_kv_, sampling, states);
            ok = r && r->size() == step.seqs.size();
            if (ok) next = std::move(*r);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
            for (ActiveSeq* s : step.seqs) finish(active, s, "", "error");
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            const auto smooth = [](double& x, double now) { x = x > 0.0 ? 0.7 * x + 0.3 * now : now; };
            if (step.decode_tokens == 0) {
                last_prefill_tps_ = static_cast<double>(step.prompt_tokens) / std::max(sec, 1e-9);
                smooth(prompt_tokens_per_s_, last_prefill_tps_);
            } else if (step.prompt_tokens == 0) {
                std::size_t produced = 0, rows = 0;
                for (const ActiveSeq* s : step.seqs) produced += s->state.guesses > 0 ? s->state.tokens.size() : 1;
                for (const std::size_t n : step.lens) rows += n;
                last_decode_tps_ = static_cast<double>(produced) / std::max(sec, 1e-9);
                smooth(decode_step_s_, sec);
                step_cost_.observe(rows, sec);
            }
            for (std::size_t i = 0, at = 0; i < step.seqs.size(); at += step.lens[i++]) {
                ActiveSeq& s = *step.seqs[i];
                const bool prompt = s.prefilling();
                if (on_slots()) {
                    const std::size_t kept = !prompt && s.state.guesses > 0 ? s.state.tokens.size() : step.lens[i]; // fed and right
                    auto& have = slots_[s.state.slot].tokens;
                    have.insert(have.end(), tokens.begin() + static_cast<std::ptrdiff_t>(at), tokens.begin() + static_cast<std::ptrdiff_t>(at + kept));
                }
                if (!prompt && s.state.guesses > 0) {
                    const std::size_t hits = s.state.tokens.size() - 1; // the last one is not its guess, or comes after all of them
                    s.lookup.judged(s.guesses, hits);
                    guessed_tokens_ += s.state.guesses;
                    right_guesses_  += hits;
                    s.past_len += hits + 1;
                    if (!on_slots()) paged_kv_.rewind_sequence(s.req.id, s.past_len);
                    continue;
                }
                s.past_len += step.lens[i];
                if (prompt && !on_slots() && prefix_cache_ && s.prompt.size() >= 2 * kMinPiece) paged_kv_.remember_prefix(s.req.id, s.prompt, s.past_len);
            }
        }
        if (on_slots()) {
            std::lock_guard<std::mutex> lk(mu_);
            slot_tokens_ = 0;
            for (const auto& s : active) slot_tokens_ += s->past_len;
        }
        for (std::size_t i = 0; i < step.seqs.size(); ++i)
            if (ActiveSeq& s = *step.seqs[i]; s.state.guesses > 0) {
                const std::vector<std::size_t> got = std::move(s.state.tokens);
                for (const std::size_t tok : got) if (!deliver(active, s, tok)) break;
            } else if (s.state.wants_token) {
                (void)deliver(active, s, next[i]);
            }
        return true;
    }

    bool ends_text(const GenerationRequest& req, std::size_t tok) const {
        return !req.ignore_eos && (tokenizer_->is_stop_token(tok) || runtime_->model()->is_eos(tok));
    }

    // False = that was the last token: `s` is gone
    bool deliver(ActiveList& active, ActiveSeq& s, std::size_t tok) {
        const auto end = [&](std::string text, std::string_view reason) { finish(active, &s, std::move(text), reason); return false; };
        if (s.max_new == 0) return end("", "length");
        if (ends_text(s.req, tok)) return end("", "stop");
        s.state.produced(tok);
        if (speculate_) s.lookup.push(tok);
        s.output.push_back(tok);
        ++s.gen_cnt;
        std::string piece = s.decoder.push(*tokenizer_, tok);
        if (s.gen_cnt >= s.max_new || s.prompt_tokens + s.gen_cnt >= max_seq_len_) return end(std::move(piece), "length");
        if (!piece.empty()) notify(s, piece, false, "");
        s.pending_tok = tok;
        return true;
    }

    // Nothing runs: take the slots of the device if the current plan has any. Needs mu_.
    void use_slots() {
        const std::size_t before = runtime_->reserved_slots();
        const std::size_t n = std::min(runtime_->reserve_slots(max_active_seqs_), max_active_seqs_);
        if (before >= n && slots_.size() == n) return; // still intact, with the prompts in them
        slots_.assign(n, Slot{});
        step_cost_ = {};
        prompt_tokens_per_s_ = decode_step_s_ = 0.0;
    }

    void paged_worker_loop() {
        ActiveList active, rejected;
        std::deque<std::unique_ptr<ActiveSeq>> paused;
        const bool cpu = runtime_->serves_on_cpu();
        bool pieces = cpu; // prompts in pieces, prefix cache and guesses: on the CPU and on devices with slots

        while (true) {
            std::vector<ActiveSeq*> full;
            bool stopping = false;
            std::size_t queued = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (active.empty() && paused.empty()) {
                    active_requests_ = 0;
                    idle_cv_.notify_all();
                }
                cv_.wait(lk, [&]() { return stop_flag_ || !queue_.empty() || !active.empty() || !paused.empty(); });
                stopping = stop_flag_;
                if (!stopping) {
                    if (active.empty() && paused.empty()) {
                        runtime_->begin_server_batch();
                        if (!cpu && options_.device_slots) use_slots();
                        pieces        = cpu || on_slots();
                        prefix_cache_ = options_.prefix_cache && pieces; // blocks on a device may belong to another plan
                        speculate_    = options_.speculate && pieces && runtime_->model()->supports_speculative();
                    }
                    grow(active, paused, full);
                    admit(active, paused, rejected);
                    queued = std::min(queue_.size() + paused.size(), max_active_seqs_ - active.size());
                    active_requests_ = active.size();
                }
                completed_requests_ += rejected.size();
            }
            for (auto& s : rejected) notify(*s, "", true, "error");
            rejected.clear();
            if (stopping) {
                while (!active.empty()) finish(active, active.back().get(), "", "cancelled");
                for (auto& s : paused) { active.push_back(std::move(s)); finish(active, active.back().get(), "", "cancelled"); }
                return; // stop() has already answered the queue
            }
            for (ActiveSeq* s : full) finish(active, s, "", "length");

            Step decode;
            for (const auto& s : active) if (!s->prefilling()) decode.add(*s, 1);
            if (!pieces) { // accelerators without slots: prompts whole, in one step with the running sequences
                for (const auto& s : active) if (s->prefilling()) decode.add(*s, s->prompt.size() - s->past_len);
                if (!decode.seqs.empty()) (void)run(active, decode);
                continue;
            }
            // Tokens first, then a piece of prompt. Two steps, because prompts and single tokens use different kernels. (Sharing one
            // pass over the weights was tried: it saved 3-10% without AMX and nothing with it.)
            const std::size_t running = decode.seqs.size();
            if (running > 0 && speculate_) add_guesses(active, decode);
            if (running > 0) (void)run(active, decode);
            const Step prompt = prompt_step(active, running, queued);
            if (!prompt.seqs.empty()) (void)run(active, prompt);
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
        if (ends_text(req, tok)) {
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
                if (ends_text(req, tok)) {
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
            } else if (ends_text(cohort[b], cur[b])) {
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
                if (ends_text(cohort[b], cur[b])) {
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
    std::condition_variable       cv_, idle_cv_;
    std::deque<GenerationRequest> queue_;
    PagedKVCache                  paged_kv_;
    ServingOptions                options_;
    std::vector<Slot>             slots_;                       // empty = the paged cache holds the sequences
    std::uint64_t                 slot_clock_ = 0;
    std::size_t                   slot_tokens_ = 0;             // of the running sequences
    double                        prompt_step_ms_ = 200.0;
    double                        prompt_tokens_per_s_ = 0.0, decode_step_s_ = 0.0;   // measured, smoothed
    bool                          prefix_cache_ = false, speculate_ = false;
    StepCost                      step_cost_;                   // of decode steps, by rows
    std::uint64_t                 guessed_tokens_ = 0, right_guesses_ = 0;
    std::uint64_t                 reused_tokens_ = 0, paused_requests_ = 0;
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

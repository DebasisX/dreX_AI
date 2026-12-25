// ContinuousBatchScheduler: an answer does not depend on the load, on how a prompt is cut into pieces, or on cached prefixes,
// and a full cache pauses requests instead of cutting them short.
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"
#include "framework/tiny_gguf.hpp"

#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/runtime.hpp"

#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

using namespace drex;
using namespace drex_test::tiny;

namespace {

struct Ask { std::vector<std::size_t> prompt; std::size_t gen = 24; SamplingParams sampling{}; };
struct Answer {
    std::string text, reason;
    std::size_t tokens = 0;
    bool operator==(const Answer&) const = default;
};
struct Outcome { std::vector<Answer> answers; ContinuousBatchScheduler::SchedulerMetrics metrics; };

class Server {
public:
    explicit Server(const fs::path& model, std::uint8_t devices = hal::kMaskCPU) {
        RuntimeOptions o;
        o.max_seq_len = 256;
        o.max_batch_size = 8;
        o.hw_mask = devices;
        o.enable_hetero = devices != hal::kMaskCPU;
        o.tune = strategy::TuneMode::Off;
        rt_ = std::make_unique<DrexRuntime>(o);
        auto archive = GgufArchive::open(model);
        ok = rt_->load_model(model).has_value() && archive && tok_.load_from_gguf(*archive);
    }
    // `at_once`: send everything together, else one after the other
    Outcome serve(const std::vector<Ask>& asks, bool at_once, ServingOptions opt, std::size_t blocks = 512) {
        Outcome out;
        out.answers.resize(asks.size());
        std::mutex mu;
        std::condition_variable cv;
        std::size_t done = 0;
        ContinuousBatchScheduler s(rt_.get(), &tok_, 8, 256, blocks, 16, opt);
        s.start();
        for (std::size_t i = 0; i < asks.size(); ++i) {
            ContinuousBatchScheduler::GenerationRequest r;
            r.prompt_tokens = asks[i].prompt;
            r.max_new_tokens = asks[i].gen;
            r.sampling = asks[i].sampling;
            r.on_delta = [&, i](std::string_view text, bool finished, std::string_view reason, std::size_t, std::size_t n) {
                std::lock_guard<std::mutex> lk(mu);
                out.answers[i].text += text;
                out.answers[i].tokens = n;
                if (finished) { out.answers[i].reason = std::string(reason); ++done; cv.notify_all(); }
            };
            (void)s.submit(std::move(r));
            if (!at_once) { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return done == i + 1; }); }
        }
        { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return done == asks.size(); }); }
        out.metrics = s.metrics();
        s.stop();
        return out;
    }
    bool ok = false;
    std::size_t device_slots(std::size_t n) { return rt_->reserve_slots(n); }
    DrexRuntime& runtime() { return *rt_; }
    const BpeTokenizer& tokenizer() const { return tok_; }

private:
    std::unique_ptr<DrexRuntime> rt_;
    BpeTokenizer tok_;
};

std::vector<std::size_t> tokens(std::size_t n, std::size_t seed, std::size_t same = 0) {
    std::vector<std::size_t> p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = i < same ? (i * 13 + 3) % kVocab : (i * 37 + seed * 101 + 5) % kVocab;
    return p;
}

} // namespace

DREX_TEST(answers_do_not_depend_on_the_load, "execution,scheduler") {
    const Files files;
    Server server(files.untied);
    CHECK(server.ok, "load");
    std::vector<Ask> asks;
    std::size_t seed = 0;
    for (const std::size_t n : {7, 150, 20, 64, 33, 100, 12, 190}) {
        Ask a{tokens(n, ++seed)};
        if (seed % 2 == 0) { a.sampling.temperature = 0.9f; a.sampling.seed = seed; a.sampling.repeat_penalty = 1.2f; a.sampling.presence_penalty = 0.4f; }
        asks.push_back(a);
    }
    const Outcome alone = server.serve(asks, false, {1000.0, false});
    for (const Answer& a : alone.answers) t.expect(a.reason == "length" && a.tokens == 24 && !a.text.empty(), "a complete answer, not '" + a.reason + "' after " + std::to_string(a.tokens));
    for (std::size_t i = 1; i < alone.answers.size(); ++i) t.expect(alone.answers[i].text != alone.answers[i - 1].text, "different prompts, different answers");
    std::printf("  e.g. %s\n", alone.answers[1].text.c_str());
    t.expect(server.serve(asks, true, {1000.0, false}).answers == alone.answers, "the same answers for eight requests at once");
    t.expect(server.serve(asks, true, {0.001, false}).answers == alone.answers, "the same answers when prompts are cut into the smallest pieces");
    t.expect(server.serve(asks, true, {0.001, true}).answers == alone.answers, "the same answers with the prefix cache");
}

DREX_TEST(guesses_do_not_change_an_answer, "execution,scheduler,speculative") {
    const Files files;
    Server server(files.untied);
    CHECK(server.ok, "load");
    std::vector<Ask> asks;
    for (std::size_t i = 0; i < 6; ++i) {
        Ask a{tokens(30 + 11 * i, i), 90}; // a tiny model soon repeats itself: many guesses are right
        for (std::size_t j = 12; j < a.prompt.size(); ++j) a.prompt[j] = a.prompt[j % 12];
        if (i % 3 == 2) { a.sampling.temperature = 0.3f; a.sampling.seed = i; a.sampling.repeat_penalty = 1.05f; a.sampling.presence_penalty = 0.1f; }
        if (i % 3 == 1) a.sampling.repeat_penalty = 1.1f; // greedy with a penalty: depends on every token before
        asks.push_back(a);
    }
    const Outcome plain = server.serve(asks, false, {100.0, true, false});
    t.expect(plain.metrics.guessed_tokens == 0, "no guesses when switched off");
    // How many guesses are made follows from measured times: few on a busy machine. Go on until right and wrong ones were seen.
    std::size_t right = 0, wrong = 0;
    for (int run = 0; run < 2 || (run < 12 && (right == 0 || wrong == 0)); ++run) {
        const bool at_once = run % 2 != 0;
        const Outcome out = server.serve(asks, at_once, {100.0, true, true});
        t.expect(out.answers == plain.answers, at_once ? "the same answers together" : "the same answers one by one");
        t.expect(out.metrics.kv_blocks_used == 0, "every block came back");
        right += out.metrics.right_guesses;
        wrong += out.metrics.guessed_tokens - out.metrics.right_guesses;
    }
    t.expect(right > 0 && wrong > 0, std::to_string(right) + " right and " + std::to_string(wrong) + " wrong guesses: both kinds are covered");
    // A cache that is too small: guesses give way to the running requests, and paused requests start again
    const Outcome tight = server.serve(asks, true, {100.0, true, true}, 24);
    for (const Answer& a : tight.answers) t.expect(a.reason == "length" && a.tokens == 90, "a complete answer, not " + std::to_string(a.tokens) + " tokens");
    t.expect(tight.metrics.kv_blocks_used == 0, "every block came back from the small cache");
}

DREX_TEST(shared_prefixes_are_computed_once, "execution,scheduler") {
    const Files files;
    Server server(files.untied);
    CHECK(server.ok, "load");
    std::vector<Ask> asks;
    for (std::size_t i = 0; i < 4; ++i) asks.push_back({tokens(150 + 5 * i, i, 100)});
    asks.push_back(asks[1]); // the very same prompt again
    const Outcome cold = server.serve(asks, false, {100.0, false}), warm = server.serve(asks, false, {100.0, true});
    t.expect(warm.answers == cold.answers, "the same answers");
    t.expect(cold.metrics.reused_prompt_tokens == 0, "nothing is reused when the cache is off");
    // three times the 96 tokens in whole blocks, then the repeated prompt of 155 except for at least 32 tokens
    t.expect(warm.metrics.reused_prompt_tokens == 3 * 96 + 112, "reused " + std::to_string(warm.metrics.reused_prompt_tokens) + " tokens");
}

DREX_TEST(a_full_cache_pauses_requests, "execution,scheduler") {
    const Files files;
    Server server(files.untied);
    CHECK(server.ok, "load");
    std::vector<Ask> asks;
    for (std::size_t i = 0; i < 6; ++i) asks.push_back({tokens(30, i), 90});
    const Outcome out = server.serve(asks, true, {100.0, true}, 20); // 320 tokens for six requests of 120
    for (const Answer& a : out.answers) t.expect(a.reason == "length" && a.tokens == 90, "a complete answer, not " + std::to_string(a.tokens) + " tokens");
    t.expect(out.metrics.paused_requests > 0, "requests had to make room");
    t.expect(out.metrics.kv_blocks_used == 0, "every block came back");
    const Outcome one = server.serve({{tokens(30, 1), 200}}, true, {100.0, true}, 8);
    t.expect(one.answers[0].reason == "length" && one.answers[0].tokens > 90, "a request that is alone ends when it fills the whole cache");
}

DREX_TEST(prefix_cache_evicts_what_was_used_longest_ago, "execution,kv") {
    PagedKVCache kv(1, 1, 8, 4, 4);
    const auto a = tokens(8, 1), b = tokens(8, 2);
    const auto put = [&](std::uint64_t id, const std::vector<std::size_t>& p) {
        t.expect(kv.allocate_sequence(id), "allocate");
        const std::size_t have = kv.reuse_prefix(id, p, 8);
        t.expect(kv.reserve_tokens(id, 8 - have), "reserve");
        kv.remember_prefix(id, p, 8);
        return have;
    };
    t.expect(put(1, a) == 0 && put(2, a) == 8 && kv.used_blocks() == 2, "a second user shares the blocks");
    kv.free_sequence(1);
    t.expect(kv.used_blocks() == 2, "shared blocks stay while somebody uses them");
    kv.free_sequence(2);
    t.expect(kv.used_blocks() == 0 && kv.free_blocks() == 4 && kv.cached_blocks() == 2, "cached blocks count as free");
    t.expect(put(3, b) == 0 && kv.cached_blocks() == 4, "empty blocks are taken first");
    kv.free_sequence(3);
    t.expect(put(4, a) == 8, "still there");
    kv.free_sequence(4);
    t.expect(put(5, tokens(8, 3)) == 0, "a third prompt fits");
    kv.free_sequence(5);
    t.expect(put(6, a) == 8, "the prompt used last survived");
    kv.free_sequence(6);
    t.expect(put(7, b) == 0, "the older one was evicted");
    kv.free_sequence(7);
}

// The same scheduler on a GPU that gives every sequence its own part of its memory (hal::IResidentTransformer::reserve_slots).
// Another number of rows takes another kernel there, whose last bits differ. So texts are only compared for requests that run alone
// and without guesses, which add rows whenever that seems to pay off.
DREX_TEST(no_request_waits_for_a_gpu_kernel_to_be_chosen, "execution,scheduler,hardware") {
    const Files files;
    Server server(files.untied, hal::kMaskGPU);
    CHECK(server.ok, "load");
    if (server.device_slots(8) != 8) { t.skip("no GPU here has serving slots"); return; }
    ContinuousBatchScheduler sched(&server.runtime(), &server.tokenizer(), 8, 256, 256, 16, {});
    sched.start();
    const auto fresh = sched.metrics();
    t.expect(fresh.completed_requests == 0 && fresh.total_prompt_tokens == 0 && fresh.total_gen_tokens == 0 && fresh.kv_blocks_used == 0 && fresh.active_requests == 0,
             "the hidden requests of start() leave no trace");
    const std::size_t trials = server.runtime().model()->kernel_search->trials;
    for (const std::size_t n : {1, 2, 4, 8}) {
        std::vector<std::thread> clients;
        for (std::size_t c = 0; c < n; ++c)
            clients.emplace_back([&, c] { (void)sched.submit_and_wait(tokens(60, 10 * n + c), 8, SamplingParams{}); });
        for (auto& c : clients) c.join();
        t.expect(server.runtime().model()->kernel_search->trials == trials, std::to_string(n) + " clients: kernels were measured while they waited");
    }
    sched.stop();
}

// llama.cpp writes a few Q4_1 matrices into Q4_0 files. A GPU without kernels for them must still run the whole model by itself.
DREX_TEST(a_rare_weight_format_keeps_the_model_on_the_gpu, "execution,hardware") {
    const Files files;
    const std::vector<std::size_t> prompt = tokens(40, 3);
    aligned_vector<float> expected;
    {
        RuntimeOptions o;
        o.max_seq_len = 256;
        o.hw_mask = hal::kMaskCPU;
        o.enable_hetero = false;
        o.tune = strategy::TuneMode::Off;
        DrexRuntime rt(o);
        CHECK(rt.load_model(files.rare).has_value(), "load on the CPU");
        auto r = rt.forward_logits(prompt);
        CHECK(r.has_value(), "logits of the CPU");
        expected = std::move(*r);
    }
    std::size_t gpus = 0;
    hal::BackendRegistry::instance().discover_all();
    for (const auto* b : hal::BackendRegistry::instance().available_backends()) {
        if (b->device_class() != hal::DeviceClass::GPU || !hal::has_resident_engine(b->kind())) continue;
        const std::string name(hal::backend_kind_name(b->kind()));
        RuntimeOptions o;
        o.max_seq_len = 256;
        o.hw_mask = hal::kMaskCPU | hal::kMaskGPU;
        o.tune = strategy::TuneMode::Quick;
        o.tuning.cache_dir = files.dir / name;
        o.tuning.benchmark_pin = name + ":" + std::to_string(b->caps().device_index) + ":gpu_resident";
        DrexRuntime rt(o);
        const auto st = rt.load_model(files.rare);
        CHECK(st.has_value(), name + ": " + (st ? "" : st.error().message));
        const auto got = rt.forward_logits(prompt);
        CHECK(got && got->size() == expected.size(), name + ": logits");
        double diff = 0.0, size = 0.0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            diff += std::pow(static_cast<double>((*got)[i]) - expected[i], 2);
            size += std::pow(static_cast<double>(expected[i]), 2);
        }
        t.expect(rt.placement_summary().find("Resident") != std::string::npos, name + " runs " + rt.placement_summary());
        t.expect(diff < 0.05 * 0.05 * size, name + ": the logits differ by " + std::to_string(100.0 * std::sqrt(diff / size)) + "%");
        std::printf("  %s: %.2f%%, %s\n", name.c_str(), 100.0 * std::sqrt(diff / size), rt.placement_summary().c_str());
        ++gpus;
    }
    if (gpus == 0) t.skip("no GPU here");
}

DREX_TEST(a_gpu_serves_every_kind_of_request, "execution,scheduler,hardware") {
    const Files files;
    Server server(files.untied, hal::kMaskGPU);
    CHECK(server.ok, "load");
    if (server.device_slots(8) != 8) { t.skip("no GPU here has serving slots"); return; }
    const auto complete = [&](const Outcome& o, std::size_t n, const char* what) {
        for (const Answer& a : o.answers) t.expect(a.reason == "length" && a.tokens == n && !a.text.empty(), std::string(what) + ": a complete answer, not '" + a.reason + "' after " + std::to_string(a.tokens));
        t.expect(o.metrics.kv_blocks_used == 0, std::string(what) + ": every slot came back, not " + std::to_string(o.metrics.kv_blocks_used) + " blocks");
    };
    std::vector<Ask> asks;
    std::size_t seed = 0;
    for (const std::size_t n : {7, 150, 20, 64, 33, 100, 12, 190, 41, 5}) { // more than there are slots
        Ask a{tokens(n, ++seed)};
        if (seed % 2 == 0) { a.sampling.temperature = 0.9f; a.sampling.seed = seed; a.sampling.repeat_penalty = 1.2f; a.sampling.presence_penalty = 0.4f; }
        asks.push_back(a);
    }
    const Outcome alone = server.serve(asks, false, {1000.0, false, false});
    complete(alone, 24, "alone");
    t.expect(server.serve(asks, false, {1000.0, false, false}).answers == alone.answers, "the same answers the second time");
    complete(server.serve(asks, true, {1000.0, false}), 24, "together");
    complete(server.serve(asks, true, {0.001, true}), 24, "prompts in the smallest pieces");

    // The prompts begin with the same 100 tokens, and the last is a repetition
    std::vector<Ask> shared;
    for (std::size_t i = 0; i < 4; ++i) shared.push_back({tokens(150 + 5 * i, i, 100)});
    shared.push_back(shared[1]);
    for (const bool at_once : {false, true}) {
        const Outcome warm = server.serve(shared, at_once, {100.0, true});
        complete(warm, 24, "shared prefix");
        if (!at_once) t.expect(warm.metrics.reused_prompt_tokens >= 3 * 96 + 112, "reused only " + std::to_string(warm.metrics.reused_prompt_tokens) + " tokens");
    }

    std::vector<Ask> repeats;
    for (std::size_t i = 0; i < 6; ++i) {
        Ask a{tokens(30 + 11 * i, i), 90};
        for (std::size_t j = 12; j < a.prompt.size(); ++j) a.prompt[j] = a.prompt[j % 12];
        if (i % 3 == 1) a.sampling.repeat_penalty = 1.1f;
        repeats.push_back(a);
    }
    for (const bool at_once : {false, true}) {
        const Outcome out = server.serve(repeats, at_once, {100.0, true, true});
        complete(out, 90, "guesses");
        t.expect(out.metrics.right_guesses > 0 && out.metrics.right_guesses <= out.metrics.guessed_tokens, "some guesses were right");
    }
}

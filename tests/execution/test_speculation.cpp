// Speculative decoding: the same tokens as plain decoding, a depth that follows the measured costs, and good guesses on repeated text
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"
#include "framework/tiny_gguf.hpp"

#include "drex/execution/runtime.hpp"
#include "drex/execution/speculation.hpp"

#include <string>
#include <vector>

using namespace drex;
using namespace drex_test::tiny;

DREX_TEST(depth_follows_the_measured_cost, "execution,speculative") {
    const std::vector<double> sure(14, 0.95), unsure{0.3, 0.1, 0.05};
    std::vector<double> right;
    for (double p = 1.0; const double x : sure) right.push_back(p *= x);
    StepCost memory_bound, compute_bound;
    for (std::size_t n = 1; n <= 16; ++n) {
        memory_bound.observe(n, 1.0 + 0.02 * static_cast<double>(n - 1));
        compute_bound.observe(n, static_cast<double>(n));
    }
    t.expect(guesses_worth_checking(memory_bound, 1, right) == 14, "cheap rows: every good guess");
    t.expect(guesses_worth_checking(memory_bound, 1, unsure) >= 1, "cheap rows: unlikely guesses too");
    t.expect(guesses_worth_checking(compute_bound, 1, right) == 0, "a row costs a token: no guesses");
    t.expect(guesses_worth_checking(memory_bound, 1, {}) == 0, "nothing to check");
    t.expect(guesses_worth_checking(memory_bound, StepCost::kMaxRows, right) == 0, "no room for more rows");
    const StepCost unknown;
    t.expect(guesses_worth_checking(unknown, 1, right) > 0, "tries before it has measured");
    StepCost partly;
    partly.observe(1, 1.0);
    partly.observe(3, 3.0);
    t.expect(partly.estimate(2) > 1.9 && partly.estimate(2) < 2.1 && partly.estimate(5) >= 4.9, "goes on at the measured slope");
}

DREX_TEST(lookup_continues_the_longest_match, "execution,speculative") {
    LookupDrafter d;
    std::vector<Guess> g;
    // "1 2 3 4" was followed by 5 6; a more recent "9 4" by 8
    d.start(std::vector<std::size_t>{1, 2, 3, 4, 5, 6, 9, 4, 8, 7, 1, 2, 3, 4});
    d.propose(3, g);
    CHECK(g.size() == 3, "three guesses");
    t.expect(g[0].token == 5 && g[1].token == 6 && g[2].token == 9, "what followed the longer match");
    t.expect(g[0].right > g[1].right && g[1].right > g[2].right, "less sure with every step");
    d.start(std::vector<std::size_t>{1, 2, 3, 1, 2, 3, 1, 2, 3});
    d.propose(7, g);
    CHECK(g.size() == 7, "guesses past the end of the text");
    for (std::size_t j = 0; j < 7; ++j) t.expect(g[j].token == 1 + j % 3, "a repeating passage goes on");
    const double before = g[0].right;
    for (int i = 0; i < 50; ++i) d.judged(g, 0);
    d.propose(7, g);
    t.expect(g.empty() || g[0].right < 0.5 * before, "learns that these guesses are wrong");
    d.start(std::vector<std::size_t>{1, 2, 3});
    d.propose(4, g);
    t.expect(g.empty(), "a new token has no match");
}

DREX_TEST(speculative_decoding_gives_the_same_tokens, "execution,speculative") {
    const Files files;
    RuntimeOptions o;
    o.max_seq_len = 256;
    o.hw_mask = hal::kMaskCPU;
    o.enable_hetero = false;
    o.tune = strategy::TuneMode::Off;
    for (const bool draft : {false, true}) {
        DrexRuntime rt(o);
        CHECK(rt.load_model(files.untied).has_value(), "load");
        if (draft) CHECK(rt.load_draft_model(files.draft).has_value(), "load draft");
        std::size_t right = 0, wrong = 0;
        for (std::size_t i = 0; i < 6; ++i) {
            std::vector<std::size_t> p(20 + 9 * i);
            for (std::size_t j = 0; j < p.size(); ++j) p[j] = (j % 11 * 37 + i * 5 + 3) % kVocab;
            SamplingParams sp;
            if (i % 3 == 1) sp.repeat_penalty = 1.1f;
            if (i % 3 == 2) { sp.temperature = 0.4f; sp.seed = i; sp.top_p = 0.95f; sp.repeat_penalty = 1.05f; sp.frequency_penalty = 0.05f; }
            GenerationStats st;
            std::vector<std::size_t> streamed;
            const auto plain = rt.generate_speculative(p, 100, sp, {false, 0});
            for (const std::size_t most : {std::size_t{0}, std::size_t{1}, std::size_t{4}}) {
                streamed.clear();
                const auto spec = rt.generate_speculative(p, 100, sp, {true, most}, [&](std::size_t tok) { streamed.push_back(tok); }, &st);
                CHECK(plain && spec, "generate");
                t.expect(*spec == *plain && streamed == *plain, "request " + std::to_string(i) + ", at most " + std::to_string(most) + (draft ? ", draft model" : ""));
                right += st.draft_accepted;
                wrong += st.draft_proposed - st.draft_accepted;
            }
        }
        t.expect(right > 0 && wrong > 0, std::to_string(right) + " right and " + std::to_string(wrong) + " wrong guesses: both kinds are covered");
        // Up to the last slot of the cache
        std::vector<std::size_t> p(200);
        for (std::size_t j = 0; j < p.size(); ++j) p[j] = j % 7 + 1;
        const auto a = rt.generate_speculative(p, 56, {}, {false, 0}), b = rt.generate_speculative(p, 56, {}, {true, 0});
        CHECK(a && b, "generate up to the end of the cache");
        t.expect(*a == *b, "the same tokens up to the end of the cache");
    }
}

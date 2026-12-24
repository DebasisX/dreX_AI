// Weights made ready while the model loads: nothing is packed or uploaded during a request, the answers do not depend on it,
// the file's own bytes stay intact, and too little memory falls back to the file layout.
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"
#include "framework/tiny_gguf.hpp"

#include "drex/execution/runtime.hpp"
#include "drex/execution/weight_prep.hpp"
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/loader/gguf.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace drex;
using namespace drex_test;

namespace {

using namespace drex_test::tiny;

RuntimeOptions options(bool prepare) {
    RuntimeOptions o;
    o.max_seq_len = 128;
    o.max_batch_size = 4;
    o.hw_mask = hal::kMaskCPU;
    o.enable_hetero = false;
    o.tune = strategy::TuneMode::Off;
    o.prepare = prepare;
    return o;
}

bool can_pack() {
    const auto* k = tile::compact_kernel();
    return k != nullptr && k->run(WeightFormat::Q4_K_PANELS) != nullptr;
}

bool can_pack(WeightFormat file) {
    const WeightFormat packed = tile::compact_format(file);
    return can_pack() && packed != WeightFormat::Empty && tile::compact_kernel()->run(packed) != nullptr;
}

std::vector<std::size_t> prompt(std::size_t n, std::size_t seed) {
    std::vector<std::size_t> p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = (i * 37 + seed * 11 + 5) % kVocab;
    return p;
}

} // namespace

DREX_TEST(weights_are_ready_before_the_first_request, "execution,weights") {
    const Files files;
    for (const fs::path& path : {files.untied, files.tied}) {
        const std::string name = path.filename().string();
        DrexRuntime ready(options(true)), lazy(options(false));
        CHECK(ready.load_model(path).has_value(), name + ": load");
        CHECK(lazy.load_model(path).has_value(), name + ": load without preparing");
        t.expect((ready.weight_report().packed_bytes > 0) == can_pack(), name + ": K-quants are packed exactly when a kernel reads them");
        t.expect(ready.weight_report().packed_bytes <= ready.weight_report().replaced_bytes * 11 / 10, name + ": packed copies are at most 10% larger");

        const auto p = prompt(48, 1);
        const auto a = ready.forward_logits(p), b = lazy.forward_logits(p);
        CHECK(a && b, name + ": logits");
        double worst = 0.0, scale = 0.0;
        for (std::size_t i = 0; i < a->size(); ++i) {
            worst = std::max(worst, static_cast<double>(std::abs((*a)[i] - (*b)[i])));
            scale = std::max(scale, static_cast<double>(std::abs((*b)[i])));
        }
        t.expect(scale > 0.0 && worst <= 0.03 * scale, name + ": packed and file layout agree, worst " + std::to_string(worst) + " of " + std::to_string(scale));

        // One request and a batch give the same tokens
        ready.reset();
        std::vector<std::vector<std::size_t>> prompts, single;
        for (std::size_t s = 0; s < 3; ++s) {
            prompts.push_back(prompt(5 + s, s));
            const auto g = ready.generate(prompts.back(), 8);
            CHECK(g.has_value(), name + ": generate");
            single.push_back(*g);
        }
        const std::vector<std::span<const std::size_t>> spans(prompts.begin(), prompts.end());
        const auto batch = ready.generate_batch(spans, 8);
        CHECK(batch.has_value(), name + ": batch");
        t.expect(*batch == single, name + ": a batch gives the same tokens as single requests");
        t.expect(ready.late_work() == SetupWork{}, name + ": nothing was packed or uploaded after loading");
    }
}

DREX_TEST(draft_model_weights_are_ready_too, "execution,weights,speculative") {
    const Files files;
    DrexRuntime rt(options(true));
    CHECK(rt.load_model(files.untied).has_value(), "load");
    CHECK(rt.load_draft_model(files.draft).has_value(), "load draft");
    const auto p = prompt(12, 4);
    const auto plain = rt.generate(p, 12);
    const auto spec = rt.generate_speculative(p, 12);
    CHECK(plain && spec, "generate");
    t.expect(*plain == *spec, "speculative decoding gives the same tokens");
    t.expect(rt.late_work() == SetupWork{}, "nothing was packed or uploaded after loading");
}

DREX_TEST(short_prompts_give_the_same_tokens_alone_and_in_a_batch, "execution,weights") {
    const Files files;
    for (const bool prepare : {true, false}) { // packed panels, and the file layout with tiles from 6 rows on
        const std::string what = prepare ? "packed: " : "file layout: ";
        DrexRuntime rt(options(prepare));
        CHECK(rt.load_model(files.untied).has_value(), "load");
        std::vector<std::vector<std::size_t>> prompts, single;
        for (const std::size_t n : {7, 13, 24}) {
            prompts.push_back(prompt(n, n));
            const auto g = rt.generate(prompts.back(), 10);
            CHECK(g.has_value(), "generate");
            single.push_back(*g);
            const auto spec = rt.generate_speculative(prompts.back(), 10); // checks several rows at once
            CHECK(spec.has_value(), "speculative");
            t.expect(*spec == *g, what + "speculative decoding gives the same tokens after " + std::to_string(n));
        }
        const std::vector<std::span<const std::size_t>> spans(prompts.begin(), prompts.end());
        const auto batch = rt.generate_batch(spans, 10);
        CHECK(batch.has_value(), "batch");
        t.expect(*batch == single, what + "the same tokens in a batch");
    }
}

DREX_TEST(only_file_pages_are_given_back, "execution,weights") {
    const Files files;
    DrexRuntime rt(options(true));
    CHECK(rt.load_model(files.untied).has_value(), "load");
    auto archive = GgufArchive::open(files.untied);
    CHECK(archive.has_value(), "open");
    std::size_t checked = 0;
    rt.model()->for_each_weight([&](const QuantLinearWeight& w, std::size_t, WeightUse) {
        if (!w.valid()) return;
        const std::size_t bytes = w.rows * w.row_bytes();
        t.expect(rt.model()->maps_file(w.ptr, bytes), "a weight in the file is recognised as such");
        for (const auto& [name, view] : archive->tensors())
            if (view.byte_size == bytes && std::memcmp(view.ptr, w.ptr, bytes) == 0) { ++checked; break; }
    });
    t.expect(checked == 2 + 7 * kLayers, "the original weights still read as in the file: " + std::to_string(checked));
    const std::vector<std::uint8_t> heap(8192);
    t.expect(!rt.model()->maps_file(heap.data(), heap.size()), "ordinary memory is never given back");
}

DREX_TEST(too_little_memory_uses_the_file_layout, "execution,weights") {
    if (!can_pack()) t.skip("no kernel for packed K-quants on this CPU");
    const Files files;
    DrexRuntime rt(options(false));
    CHECK(rt.load_model(files.untied).has_value(), "load");
    auto& model = const_cast<IModel&>(*rt.model());
    const auto pack = [&](std::size_t limit) {
        PreparedWeights w;
        PreparedWeights::Options o;
        o.mode = strategy::TuneMode::Off;
        o.ram_limit = limit;
        w.prepare(model, rt.planner(), rt.pool(), o);
        return w;
    };
    const PreparedWeights none = pack(1000), all = pack(std::size_t{1} << 30);
    t.expect(none.empty() && !none.report().note.empty(), "nothing is packed, and the report says why");
    t.expect(!all.empty() && all.report().note.empty(), "with enough memory everything is packed");
    model.for_each_weight([&](const QuantLinearWeight& w, std::size_t, WeightUse use) {
        t.expect(&none.resolve(w) == &w, "the file layout is used");
        // Which formats have a packed kernel depends on the CPU: plain AVX2 has none for Q6_K
        if (use == WeightUse::Multiply) t.expect(all.resolve(w).format == (can_pack(w.format) ? tile::compact_format(w.format) : w.format), "the packed copy is found where there is a kernel");
    });
}

DREX_TEST(measured_layout_is_stored, "execution,weights") {
    if (!can_pack()) t.skip("no kernel for packed K-quants on this CPU");
    const Files files;
    RuntimeOptions o = options(true);
    o.tune = strategy::TuneMode::Auto;
    o.tuning.cache_dir = files.dir / "cache";
    o.tuning.startup_budget_s = 0.1;
    std::vector<bool> packed;
    for (int start = 0; start < 2; ++start) {
        DrexRuntime rt(o);
        CHECK(rt.load_model(files.untied).has_value(), "load");
        const std::size_t formats = can_pack(WeightFormat::GGUF_Q6_K) ? 2 : 1; // of Q4_K and Q6_K
        CHECK(rt.weight_report().choices.size() == formats, "one choice for each format with a packed kernel");
        for (const auto& c : rt.weight_report().choices) {
            if (start == 1 && c.why != "stored") t.skip("the first start had no time to measure");
            packed.push_back(c.layout != c.format);
        }
    }
    for (std::size_t i = 0; i < packed.size() / 2; ++i) t.expect(packed[i] == packed[i + packed.size() / 2], "the second start uses the stored answer");
}

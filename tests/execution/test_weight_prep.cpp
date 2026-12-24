// Weights made ready while the model loads: nothing is packed or uploaded during a request, the answers do not depend on it,
// the file's own bytes stay intact, and too little memory falls back to the file layout.
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"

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

namespace fs = std::filesystem;

constexpr std::uint32_t kHidden = 256, kFfn = 512, kLayers = 2, kHeads = 4, kKvHeads = 2, kVocab = 320;

struct Tensor { std::string name; std::vector<std::uint64_t> ne; GgmlType type; std::vector<std::uint8_t> data; };

// Random super-blocks of 256 columns with small, finite scales
std::vector<std::uint8_t> k_quant(GgmlType type, std::size_t rows, std::size_t cols, std::mt19937& rng) {
    const bool six = type == GgmlType::Q6_K;
    const std::size_t block = six ? 210 : 144;
    std::vector<std::uint8_t> out(rows * cols / 256 * block);
    for (auto& b : out) b = static_cast<std::uint8_t>(rng());
    const std::uint16_t d = 0x0A00, dmin = 0x1000; // about 1.8e-4 and 4.9e-4
    for (std::size_t p = 0; p < out.size(); p += block) {
        if (six) {
            for (std::size_t i = 0; i < 16; ++i) out[p + 192 + i] = static_cast<std::uint8_t>(16 + rng() % 48);
            std::memcpy(out.data() + p + 208, &d, 2);
        } else {
            std::memcpy(out.data() + p, &d, 2);
            std::memcpy(out.data() + p + 2, &dmin, 2);
        }
    }
    return out;
}

void write_model(const fs::path& path, bool tied, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<Tensor> tensors;
    const auto ones = [&](const std::string& name) {
        const std::vector<float> v(kHidden, 1.0f);
        std::vector<std::uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        tensors.push_back({name, {kHidden}, GgmlType::F32, b});
    };
    const auto matrix = [&](const std::string& name, GgmlType type, std::uint64_t cols, std::uint64_t rows) {
        tensors.push_back({name, {cols, rows}, type, k_quant(type, rows, cols, rng)});
    };
    const std::uint64_t kv = kHidden / kHeads * kKvHeads;
    matrix("token_embd.weight", GgmlType::Q4_K, kHidden, kVocab);
    ones("output_norm.weight");
    if (!tied) matrix("output.weight", GgmlType::Q6_K, kHidden, kVocab);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        ones(b + "attn_norm.weight");
        ones(b + "ffn_norm.weight");
        matrix(b + "attn_q.weight", GgmlType::Q4_K, kHidden, kHidden);
        matrix(b + "attn_k.weight", GgmlType::Q4_K, kHidden, kv);
        matrix(b + "attn_v.weight", GgmlType::Q4_K, kHidden, kv);
        matrix(b + "attn_output.weight", GgmlType::Q4_K, kHidden, kHidden);
        matrix(b + "ffn_gate.weight", GgmlType::Q4_K, kHidden, kFfn);
        matrix(b + "ffn_up.weight", GgmlType::Q4_K, kHidden, kFfn);
        matrix(b + "ffn_down.weight", GgmlType::Q6_K, kFfn, kHidden);
    }

    std::ofstream f(path, std::ios::binary);
    const auto raw = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    const auto text = [&](const std::string& s) { raw(static_cast<std::uint64_t>(s.size())); f.write(s.data(), static_cast<std::streamsize>(s.size())); };
    const auto u32 = [&](const std::string& k, std::uint32_t v) { text(k); raw(std::uint32_t{4}); raw(v); };
    const auto f32 = [&](const std::string& k, float v) { text(k); raw(std::uint32_t{6}); raw(v); };
    f.write("GGUF", 4);
    raw(std::uint32_t{3});
    raw(static_cast<std::uint64_t>(tensors.size()));
    raw(std::uint64_t{9});
    text("general.architecture"); raw(std::uint32_t{8}); text("llama");
    u32("llama.embedding_length", kHidden);
    u32("llama.feed_forward_length", kFfn);
    u32("llama.block_count", kLayers);
    u32("llama.attention.head_count", kHeads);
    u32("llama.attention.head_count_kv", kKvHeads);
    u32("llama.context_length", 256);
    f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    f32("llama.rope.freq_base", 10000.0f);
    std::uint64_t offset = 0;
    for (const Tensor& t : tensors) {
        text(t.name);
        raw(static_cast<std::uint32_t>(t.ne.size()));
        for (const std::uint64_t d : t.ne) raw(d);
        raw(static_cast<std::uint32_t>(t.type));
        raw(offset);
        offset = (offset + t.data.size() + 31) & ~std::uint64_t{31};
    }
    const auto pad = [&](std::size_t n) { for (; n % 32 != 0; ++n) f.put('\0'); };
    pad(static_cast<std::size_t>(f.tellp()));
    for (const Tensor& t : tensors) { f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size())); pad(t.data.size()); }
}

struct Files {
    fs::path dir = fs::temp_directory_path() / ("drex_weight_prep_" + std::to_string(std::random_device{}()));
    fs::path untied = dir / "untied.gguf", tied = dir / "tied.gguf", draft = dir / "draft.gguf";
    Files() { fs::create_directories(dir); write_model(untied, false, 1); write_model(tied, true, 2); write_model(draft, true, 3); }
    ~Files() { std::error_code ec; fs::remove_all(dir, ec); }
};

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
        if (use == WeightUse::Multiply) t.expect(tile::is_compact(all.resolve(w).format), "the packed copy is found");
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
        CHECK(rt.weight_report().choices.size() == 2, "one choice for each of the two formats");
        for (const auto& c : rt.weight_report().choices) {
            if (start == 1 && c.why != "stored") t.skip("the first start had no time to measure");
            packed.push_back(c.layout != c.format);
        }
    }
    t.expect(packed[0] == packed[2] && packed[1] == packed[3], "the second start uses the stored answer");
}

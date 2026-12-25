// Serving slots (IResidentTransformer::forward_slots) of every GPU here that has them: a batch gives each sequence the logits it
// gets alone, for every number of rows, every weight format, prompts in pieces, copied slots and every kernel for few rows.
#include "framework/drex_test.hpp"

#include "drex/hal/backend.hpp"
#include "drex/hal/kernel_search.hpp"
#include "drex/hal/resident_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace drex;
using namespace drex::hal;

namespace {

constexpr std::size_t H = 256, I = 512, V = 328, kHeads = 4, kKvHeads = 2, kHead = 64, kLayers = 2, kMaxSeq = 96, kSlots = 16;

// How large the numbers of a model get: the activations of the feed-forward block, how much its last product adds to that, and the keys, which attention
// scales down again
struct Loud { const char* name = ""; float up = 1.0f, down = 1.0f, keys = 1.0f; };

struct Model {
    ResidentModelDesc desc;
    std::list<std::vector<std::uint8_t>> bytes; // stable addresses
    std::list<std::vector<float>> floats;
    std::list<std::vector<bf16>> halves;
    std::mt19937 rng{7};

    QuantLinearWeight weight(WeightFormat fmt, std::size_t rows, std::size_t cols, float scale = 1.0f) {
        std::normal_distribution<float> normal(0.0f, scale / std::sqrt(static_cast<float>(cols)));
        std::vector<float> w(rows * cols);
        for (float& x : w) x = normal(rng);
        if (fmt == WeightFormat::BF16) {
            auto& b = halves.emplace_back(w.size());
            for (std::size_t i = 0; i < w.size(); ++i) b[i] = bf16::from_float(w[i]);
            return QuantLinearWeight(mdspan2d<const bf16>(b.data(), rows, cols));
        }
        auto& out = bytes.emplace_back();
        const auto put16 = [&](std::uint16_t v) { out.push_back(static_cast<std::uint8_t>(v)); out.push_back(static_cast<std::uint8_t>(v >> 8)); };
        if (fmt == WeightFormat::F16) {
            for (const float x : w) put16(fp16_from_float(x));
        } else {
            for (std::size_t b = 0; b < w.size(); b += 32) {
                float big = 0.0f;
                for (std::size_t i = 0; i < 32; ++i) if (std::fabs(w[b + i]) > std::fabs(big)) big = w[b + i];
                const bool q4 = fmt == WeightFormat::GGUF_Q4_0;
                const float d = q4 ? big / -8.0f : std::fabs(big) / 127.0f;
                put16(fp16_from_float(d));
                const auto q = [&](std::size_t i) { return static_cast<int>(std::lround(w[b + i] / d)); };
                if (q4) for (std::size_t i = 0; i < 16; ++i)
                    out.push_back(static_cast<std::uint8_t>(std::clamp(q(i) + 8, 0, 15) | std::clamp(q(i + 16) + 8, 0, 15) << 4));
                else for (std::size_t i = 0; i < 32; ++i) out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(std::clamp(q(i), -127, 127))));
            }
        }
        return QuantLinearWeight(fmt, out.data(), rows, cols);
    }
    static std::uint16_t fp16_from_float(float f) { // normal numbers and zero are enough here
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        const int e = static_cast<int>(u >> 23 & 255) - 112;
        if (e <= 0) return static_cast<std::uint16_t>(u >> 16 & 0x8000);
        return static_cast<std::uint16_t>((u >> 16 & 0x8000) | ((static_cast<std::uint32_t>(e) << 10 | (u >> 13 & 1023)) + (u >> 12 & 1)));
    }
    const bf16* ones(std::size_t n) { return halves.emplace_back(n, bf16::from_float(1.0f)).data(); }

    explicit Model(WeightFormat fmt, const Loud& loud = Loud()) {
        desc.hidden_size = H; desc.intermediate_size = I; desc.vocab_size = V; desc.num_heads = kHeads; desc.num_kv_heads = kKvHeads;
        desc.head_dim = desc.rotary_dim = kHead; desc.max_seq_len = kMaxSeq; desc.max_batch_size = 1;
        desc.has_lm_head = true; desc.final_norm_eps = 1e-5f; desc.final_norm_w = ones(H); desc.lm_head_w = weight(fmt, V, H);
        auto &c = floats.emplace_back(kMaxSeq * kHead / 2), &s = floats.emplace_back(kMaxSeq * kHead / 2);
        for (std::size_t p = 0; p < kMaxSeq; ++p)
            for (std::size_t i = 0; i < kHead / 2; ++i) {
                const double a = static_cast<double>(p) * std::pow(10000.0, -2.0 * static_cast<double>(i) / kHead);
                c[p * kHead / 2 + i] = static_cast<float>(std::cos(a));
                s[p * kHead / 2 + i] = static_cast<float>(std::sin(a));
            }
        desc.cos_table = c.data(); desc.sin_table = s.data();
        for (std::size_t l = 0; l < kLayers; ++l) {
            ResidentLayerDesc d;
            d.norm_eps = 1e-5f; d.in_norm_w = ones(H); d.post_norm_w = ones(H);
            d.wq = weight(fmt, kHeads * kHead, H); d.wk = weight(fmt, kKvHeads * kHead, H, loud.keys); d.wv = weight(fmt, kKvHeads * kHead, H);
            d.wo = weight(fmt, H, kHeads * kHead);
            d.w_gate = weight(fmt, I, H); d.w_up = weight(fmt, I, H, loud.up); d.w_down = weight(fmt, H, I, loud.down);
            d.bq = floats.emplace_back(kHeads * kHead, 0.05f).data();
            d.bk = floats.emplace_back(kKvHeads * kHead, -0.03f).data();
            d.bv = floats.emplace_back(kKvHeads * kHead, 0.02f).data();
            if (loud.keys != 1.0f) d.attn_scale_override = 1.0f / (loud.keys * std::sqrt(static_cast<float>(kHead)));
            desc.layers.push_back(d);
        }
    }
};

// Sequence i has a prompt of a length of its own and then one more token
struct Sequence { std::size_t prompt; std::vector<bf16> hidden; std::vector<float> logits; };

struct Engine {
    std::unique_ptr<IResidentTransformer> e;
    std::string error;
    // One step for the given sequences, `from` to `to` of each; returns the logits of the last row of those that end after their prompt
    struct Part { const Sequence* s; std::size_t slot, from, to; bool out; };
    std::vector<std::vector<float>> step(const std::vector<Part>& parts) {
        std::vector<std::size_t> tokens, slots, lens, past, rows;
        std::vector<bf16> hidden;
        for (const Part& p : parts) {
            hidden.insert(hidden.end(), p.s->hidden.begin() + static_cast<std::ptrdiff_t>(p.from * H), p.s->hidden.begin() + static_cast<std::ptrdiff_t>(p.to * H));
            tokens.resize(hidden.size() / H);
            slots.push_back(p.slot); lens.push_back(p.to - p.from); past.push_back(p.from);
            if (p.out) rows.push_back(tokens.size() - 1);
        }
        std::uint64_t ops = 0, linear_rows = 0;
        auto r = e->forward_slots({tokens, hidden.data(), slots, lens, past, rows, true}, ops, linear_rows);
        if (!r) { error = r.error().message; return {}; }
        std::vector<std::vector<float>> out;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            out.emplace_back(r->logits + i * V, r->logits + (i + 1) * V);
            const auto best = static_cast<std::size_t>(std::max_element(out.back().begin(), out.back().end()) - out.back().begin());
            if (out.back()[r->best[i]] < out.back()[best]) error = "`best` is not the largest logit";
        }
        return out;
    }
};

double difference(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double d = 0.0, n = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
    return std::isfinite(d) ? std::sqrt(d / n) : 1e9;
}

std::vector<std::unique_ptr<IComputeBackend>> gpus() {
    std::vector<std::unique_ptr<IComputeBackend>> out;
    const auto add = [&](std::unique_ptr<IComputeBackend> b) { if (b && b->initialize()) out.push_back(std::move(b)); };
    for (auto& b : create_all_cuda_backends()) add(std::move(b));
    for (auto& b : create_all_rocm_backends()) add(std::move(b));
    add(create_vulkan_backend());
    add(create_opencl_backend());
    return out;
}

const char* name_of(WeightFormat f) { return f == WeightFormat::BF16 ? "BF16" : f == WeightFormat::F16 ? "F16" : f == WeightFormat::GGUF_Q8_0 ? "Q8_0" : "Q4_0"; }

} // namespace

DREX_TEST(serving_slots_match_single_requests, "hal,hardware,resident,serving") {
    std::size_t engines = 0;
    for (auto& gpu : gpus()) {
        const bool cuda = gpu->kind() == BackendKind::CUDA;
        for (const WeightFormat fmt : {WeightFormat::GGUF_Q4_0, WeightFormat::GGUF_Q8_0, WeightFormat::F16, WeightFormat::BF16}) {
            Model model(fmt);
            const std::string what = std::string(backend_kind_name(gpu->kind())) + " " + name_of(fmt);
            std::vector<Sequence> seq(kSlots);
            std::normal_distribution<float> normal(0.0f, 1.0f);
            for (std::size_t i = 0; i < kSlots; ++i) {
                seq[i].prompt = 2 + i * 5 % 23;
                seq[i].hidden.resize((seq[i].prompt + 1) * H);
                for (bf16& x : seq[i].hidden) x = bf16::from_float(normal(model.rng));
            }
            const auto slot_of = [](std::size_t i) { return (i * 7 + 3) % kSlots; };
            double worst = 0.0;
            const auto compare = [&](const std::vector<std::vector<float>>& got, std::size_t first, const std::string& how) {
                double d = 0.0;
                for (std::size_t i = 0; i < got.size(); ++i) d = std::max(d, difference(got[i], seq[first + i].logits));
                worst = std::max(worst, d);
                t.expect(!got.empty() && d < 0.03, what + ", " + how + ": differs by " + std::to_string(100.0 * d) + "%");
            };
            const auto make = [&](const std::shared_ptr<strategy::KernelSearch>& search) {
                Engine x;
                model.desc.kernel_search = search;
                if (auto e = gpu->create_resident_transformer(model.desc)) x.e = std::move(*e);
                if (x.e && x.e->reserve_slots(kSlots) != kSlots) x.e.reset();
                return x;
            };
            const auto prompts = [&](Engine& x) {
                std::vector<Engine::Part> all;
                for (std::size_t i = 0; i < kSlots; ++i) all.push_back({&seq[i], slot_of(i), 0, seq[i].prompt, false});
                (void)x.step(all);
            };
            const auto decode = [&](Engine& x, std::size_t n, const std::string& how) {
                std::vector<Engine::Part> some;
                for (std::size_t i = 0; i < n; ++i) some.push_back({&seq[i], slot_of(i), seq[i].prompt, seq[i].prompt + 1, true});
                for (int again = 0; again < 3; ++again) // the third time from the recorded command list
                    compare(x.step(some), 0, std::to_string(n) + " rows" + how);
            };

            const auto search = std::make_shared<strategy::KernelSearch>();
            Engine x = make(search);
            if (!x.e) continue;
            ++engines;
            // One matrix kernel for everything (CudaResidentTransformer::GemmPlan)
            const auto fixed = [&](int choice) {
                const auto s = std::make_shared<strategy::KernelSearch>(*search);
                s->offline = true;
                for (auto& [key, value] : s->choices)
                    if (key.ends_with(".stream") || key.ends_with(".cached")) value = choice;
                return s;
            };
            {
                // The reference: every sequence alone, all in the same slot, on CUDA with the matrix kernels of cuBLAS
                constexpr int kBf16 = 1 << 8 | 100, kF16 = 6 << 8 | 100, kUnpacked = 3 << 8 | 100;
                Engine r = cuda ? make(fixed(fmt == WeightFormat::BF16 ? kBf16 : fmt == WeightFormat::F16 ? kF16 : kUnpacked)) : Engine{};
                Engine& one = r.e ? r : x;
                for (auto& s : seq) {
                    (void)one.step({{&s, 5, 0, s.prompt, false}});
                    auto out = one.step({{&s, 5, s.prompt, s.prompt + 1, true}});
                    if (out.size() == 1) s.logits = std::move(out[0]);
                }
                t.expect(one.error.empty(), one.error);
            }
            prompts(x);
            for (const std::size_t n : {1, 2, 3, 4, 7, 8, 13, 16}) decode(x, n, "");
            // A piece of a prompt next to decoding sequences, then the rest of it
            const Sequence& last = seq[4];
            (void)x.step({{&seq[0], slot_of(0), seq[0].prompt, seq[0].prompt + 1, true}, {&last, slot_of(4), 0, 9, false}, {&seq[1], slot_of(1), seq[1].prompt, seq[1].prompt + 1, true}});
            compare(x.step({{&seq[3], slot_of(3), seq[3].prompt, seq[3].prompt + 1, true}, {&last, slot_of(4), 9, last.prompt + 1, true}}), 3, "a prompt in two pieces");
            t.expect(x.e->copy_slot(slot_of(2), slot_of(9), seq[2].prompt).has_value(), "copy a slot");
            compare(x.step({{&seq[2], slot_of(9), seq[2].prompt, seq[2].prompt + 1, true}}), 2, "a copied slot");

            // Every kernel for few rows, FewRows1 to Tiles4, not only the ones that are fastest here
            for (int mode = 19; cuda && mode <= 24; ++mode) {
                Engine y = make(fixed(mode << 8));
                if (!y.e) { t.expect(false, "an engine with fixed kernels"); break; }
                prompts(y);
                for (const std::size_t n : {2, 4, 5, 8, 16}) decode(y, n, ", kernel " + std::to_string(mode));
                t.expect(y.error.empty(), y.error);
            }
            t.expect(x.error.empty(), x.error);
            std::printf("  %-12s largest difference %.2f%%\n", what.c_str(), 100.0 * worst);
        }
    }
    if (engines == 0) t.skip("no GPU here has serving slots");
}

// Matrix units multiply F16, which ends at 65504, and long prompts may be summed in it too. These models go far beyond that: a prompt in one step must
// give what it gives in pieces of 16 tokens, and so must every other way to run a prompt. Large results show in the hidden state. Large keys do not: a
// score of minus infinity just removes a token, so an engine has to know about them before.
DREX_TEST(long_prompts_survive_sums_beyond_f16, "hal,hardware,resident,serving") {
    std::size_t engines = 0;
    for (auto& gpu : gpus()) {
        for (const WeightFormat fmt : {WeightFormat::GGUF_Q4_0, WeightFormat::GGUF_Q8_0, WeightFormat::F16, WeightFormat::BF16}) {
            for (const Loud& loud : {Loud{}, Loud{", large sums", 550.0f, 550.0f}, Loud{", large activations", 1.0e5f}, Loud{", large keys", 1.0f, 1.0f, 5.0e4f}}) {
                Model model(fmt, loud);
                const std::string what = std::string(backend_kind_name(gpu->kind())) + " " + name_of(fmt) + loud.name;
                Sequence s{kMaxSeq - 4, {}, {}};
                std::normal_distribution<float> normal(0.0f, 1.0f);
                s.hidden.resize((s.prompt + 1) * H);
                for (bf16& x : s.hidden) x = bf16::from_float(normal(model.rng));
                const auto search = std::make_shared<strategy::KernelSearch>();
                const auto make = [&](std::size_t slots) {
                    Engine x;
                    model.desc.kernel_search = search;
                    if (auto e = gpu->create_resident_transformer(model.desc)) x.e = std::move(*e);
                    if (x.e && slots > 0 && x.e->reserve_slots(slots) != slots) x.e.reset();
                    return x;
                };
                Engine x = make(2);
                if (!x.e) continue;
                ++engines;
                // A model as small as this one may well be fastest with kernels that sum in F32. So take one that uses F16 wherever there is one.
                // Vulkan (`kernel_choice`): 5 kernels for few rows, then 10 matrix tiles, then the same 10 for copies; the first is for 16 rows, the fifth
                // sums in F16.
                // CUDA (`GemmPlan`): mode * 256 + algorithm 99; mode 5 and 9 sum in F16, 6 sums in F32 and stores F16.
                (void)x.step({{&s, 1, 0, s.prompt, true}});
                std::size_t forced = 0;
                for (auto& [id, choice] : search->choices) {
                    const bool half = id.ends_with(".half") || id.find(".half.") != std::string::npos;
                    if (id.starts_with("vulkan.") && id.find(".128.half") != std::string::npos) { choice = id.ends_with(".copy") ? 15 + 4 : 5 + 4; ++forced; }
                    if (id.starts_with("vulkan.") && (id.ends_with(".16") || id.find(".16.half") != std::string::npos)) { choice = 5; ++forced; }
                    if (id.starts_with("cuda.") && half) { choice = (fmt == WeightFormat::F16 ? 5 : 9) * 256 + 99; ++forced; }
                    if (id.starts_with("cuda.") && !half && fmt == WeightFormat::F16 && choice >= 256) { choice = 6 * 256 + 99; ++forced; }
                }
                if (gpu->kind() == BackendKind::CUDA && fmt != WeightFormat::BF16) t.expect(forced > 0, what + ": no kernel with sums in F16 to test");
                if (forced > 0) x = make(2);
                std::vector<std::vector<float>> pieces;
                for (std::size_t at = 0; at < s.prompt; at += 16) pieces = x.step({{&s, 0, at, std::min(at + 16, s.prompt), at + 16 >= s.prompt}});
                const auto after_pieces = x.step({{&s, 0, s.prompt, s.prompt + 1, true}});
                if (!t.expect(pieces.size() == 1 && after_pieces.size() == 1, what + ": " + x.error)) continue;
                double worst = 0.0;
                const auto compare = [&](const std::vector<float>& got, const std::vector<float>& want, const std::string& how) {
                    const double d = difference(got, want);
                    worst = std::max(worst, d);
                    t.expect(d < 0.05, what + how + ": differs by " + std::to_string(100.0 * d) + "%");
                };
                for (int again = 0; again < 2; ++again) {
                    const auto whole = x.step({{&s, 1, 0, s.prompt, true}});
                    const auto after = x.step({{&s, 1, s.prompt, s.prompt + 1, true}}); // reads the keys and values of the prompt
                    if (!t.expect(whole.size() == 1 && after.size() == 1, what + ": " + x.error)) break;
                    compare(whole[0], pieces[0], "");
                    compare(after[0], after_pieces[0], ", next token");
                }
                if (!*loud.name) { std::printf("  %-32s largest difference %.2f%%\n", what.c_str(), 100.0 * worst); continue; }
                // The other ways, each with an engine that has not seen an overflow
                const std::size_t best = static_cast<std::size_t>(std::max_element(pieces[0].begin(), pieces[0].end()) - pieces[0].begin());
                const std::size_t lens[1] = {s.prompt}, past[1] = {0};
                std::uint64_t ops = 0, rows = 0;
                if (Engine y = make(0); y.e) {
                    std::vector<float> logits(V);
                    const auto st = y.e->forward_logits(s.hidden.data(), lens, past, logits.data(), ops, rows);
                    t.expect(st.has_value(), what + ", logits");
                    compare(logits, pieces[0], ", logits");
                }
                if (Engine y = make(0); y.e) {
                    const auto r = y.e->forward_greedy(s.hidden.data(), s.prompt, 0, ops, rows);
                    t.expect(r && *r == best, what + ", greedy");
                }
                if (Engine y = make(0); y.e) {
                    const auto r = y.e->forward_batch_greedy(s.hidden.data(), lens, past, ops, rows);
                    t.expect(r && r->size() == 1 && (*r)[0] == best, what + ", batch");
                }
                if (Engine y = make(0); y.e) {
                    const auto r = y.e->forward_verify_greedy(s.hidden.data(), s.prompt, 0, ops, rows);
                    t.expect(r && r->size() == s.prompt && r->back() == best, what + ", verify");
                }
                if (Engine y = make(0); y.e) { // in place: the input is gone when the result arrives
                    std::vector<bf16> io(s.hidden.begin(), s.hidden.begin() + static_cast<std::ptrdiff_t>(s.prompt * H)), other(io.size());
                    const auto a = y.e->forward_layers(io.data(), io.data(), lens, past, ops, rows);
                    const auto b = y.e->forward_layers(s.hidden.data(), other.data(), lens, past, ops, rows); // the engine sums in F32 by now
                    std::vector<float> u, v;
                    for (std::size_t i = 0; i < io.size(); ++i) { u.push_back(io[i].to_float()); v.push_back(other[i].to_float()); }
                    t.expect(a.has_value() && b.has_value(), what + ", layers");
                    compare(u, v, ", layers in place");
                }
                std::printf("  %-32s largest difference %.2f%%\n", what.c_str(), 100.0 * worst);
            }
        }
    }
    if (engines == 0) t.skip("no GPU here has serving slots");
}

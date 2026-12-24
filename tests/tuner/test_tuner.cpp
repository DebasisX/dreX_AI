// Joint kernel search and workload descriptors on synthetic cost models with a known optimum.
// Time is simulated, so results do not depend on the machine running the tests.
#include "framework/drex_test.hpp"
#include "drex/tuner/joint_tuner.hpp"
#include "drex/models/layers/lm_head.hpp"
#include "drex/profiler/roofline.hpp"
#include "drex/tuner/strategy.hpp"
#include "drex/tuner/strategy_optimizer.hpp"
#include "drex/profiler/workload.hpp"
#include "drex/common/json_write.hpp"
#include "drex/execution/perf_monitor.hpp"
#include "drex/tuner/strategy_store.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#ifdef near
#undef near
#endif

using namespace drex;
using namespace drex::strategy;

namespace {

// Simulated machine: cost(policy) seconds per sample, optional noise, and a budget that it consumes
struct Sim {
    std::function<double(const CpuDtypeKernelPolicy&)> cost;
    double noise  = 0.0;
    double budget = 1e9;
    double spent  = 0.0;
    std::uint64_t state = 7;

    double uniform() { // [-1, 1)
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(state >> 11) / 4503599627370496.0 - 1.0;
    }
    JointSearchResult run(const std::vector<KernelCandidate>& c) {
        return joint_search(
            c,
            [&](std::size_t i) {
                const double s = cost(c[i].policy) * (1.0 + noise * uniform());
                if (std::isfinite(s) && s > 0.0) spent += s;
                return s;
            },
            [&] { return budget - spent; });
    }
};

TrialMetrics metrics_of(double first, double step) { return {first, step, step * 1.2}; }

CpuDtypeKernelPolicy policy(std::size_t nr, std::size_t unroll, PrefetchHint hint = PrefetchHint::None, std::size_t dist = 0) {
    return with_gemv(CpuDtypeKernelPolicy{}, nr, unroll, hint, dist, 0, false);
}

OperatorShape shape(const char* role, std::size_t n, std::size_t k, std::size_t streams, std::size_t count) {
    OperatorShape o;
    o.role = role; o.fmt = WeightFormat::F16; o.N = n; o.K = k;
    o.row_bytes = k * 2; o.stream_row_bytes = k * 2 * streams; o.per_forward = count;
    return o;
}

} // namespace

DREX_TEST(candidates_keep_incumbent_and_baseline, "core,strategy") {
    const auto inc = policy(2, 4, PrefetchHint::T0, 512);
    const auto c = gemv_candidates(inc);
    t.expect(c[0].policy == inc && c[0].pinned, "incumbent is first");
    t.expect(c[1].pinned && c[1].policy == policy(1, 8), "NR=1, unroll 8, no prefetch is always a candidate");
    bool unique = true;
    for (std::size_t i = 0; i < c.size(); ++i)
        for (std::size_t j = i + 1; j < c.size(); ++j) unique = unique && !(c[i].policy == c[j].policy);
    t.expect(unique, "no duplicate trials");
    t.expect(gemv_candidates(policy(1, 8))[0].policy == policy(1, 8), "the baseline may itself be the incumbent");
}

// The screened head must return the F16 argmax for every input, also when rows are nearly or exactly equal
DREX_TEST(screened_head_is_exact, "core,strategy") {
    const HardwareProfile hw = HardwareProfile::probe_live();
    ThreadPool pool(hw);
    RuntimePlanner planner(hw);
    constexpr std::size_t V = 6001, K = 288; // rows and columns that leave a remainder in the kernels
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<std::uint16_t> file(V * K);
    for (auto& h : file) h = f32_to_fp16(0.02f * g(rng));
    for (std::size_t k = 0; k < K; ++k) file[900 * K + k] = file[4100 * K + k] = file[17 * K + k]; // exact ties
    for (std::size_t k = 0; k < K; ++k) file[5000 * K + k] = static_cast<std::uint16_t>(file[18 * K + k] + (k % 40 == 0)); // almost equal
    for (std::size_t k = 0; k < K; ++k) file[33 * K + k] = 0;
    const QuantLinearWeight w(WeightFormat::F16, reinterpret_cast<const std::uint8_t*>(file.data()), V, K);
    const auto screen = HeadScreen::build(w, pool);
    if (!t.expect(screen != nullptr, "built")) return;
    t.expect(screen->bytes() < 8 * V * K / 10, "it is much smaller than the F16 weights");
    const LmHead head(w);
    aligned_vector<bf16> x(K);
    std::size_t wrong = 0, full = 0;
    const int rounds = 400;
    for (int r = 0; r < rounds; ++r) {
        // Some inputs point at one row (a confident model, also at tied rows), others are pure noise
        const std::size_t aim = r % 4 == 0 ? 17 : r % 4 == 1 ? 18 : rng() % V;
        for (std::size_t k = 0; k < K; ++k)
            x[k] = bf16::from_float((r % 4 == 3 ? 0.0f : 60.0f * fp16_to_f32(file[aim * K + k])) + g(rng));
        // Reference: every row with the same kernel, the lowest index wins a tie
        aligned_vector<float> xf(K);
        simd::bf16_to_f32_row(x.data(), xf.data(), K);
        std::size_t want = 0;
        float top = std::numeric_limits<float>::lowest();
        for (std::size_t n = 0; n < V; ++n) {
            float v = 0.0f;
            ops::detail::gemv_f16_rows<1, 8, 0>(&v, xf.data(), file.data() + n * K, K, K, 0, nullptr);
            if (v > top) { top = v; want = n; }
        }
        const std::size_t got = screen->argmax(std::span<const bf16>(x.data(), K), planner, pool);
        if (got == HeadScreen::kNone) ++full;
        else wrong += got != want ? 1 : 0;
        planner.set_head_screen(screen.get());
        wrong += head.forward_argmax(std::span<const bf16>(x.data(), K), planner, pool) != want ? 1 : 0;
        planner.set_head_screen(nullptr);
    }
    t.expect(wrong == 0, std::to_string(wrong) + " wrong choices");
    t.expect(full < rounds / 2, std::to_string(full) + " of " + std::to_string(rounds) + " inputs needed the full pass");
    for (auto& v : x) v = bf16::from_float(0.0f);
    planner.set_head_screen(screen.get());
    t.expect(head.forward_argmax(std::span<const bf16>(x.data(), K), planner, pool) == 0, "all logits equal: the full pass takes over");
    file[5] = 0x7E00; // NaN
    t.expect(HeadScreen::build(w, pool) == nullptr, "non-finite weights are refused");
    const QuantLinearWeight q4(WeightFormat::GGUF_Q4_0, w.ptr, 16, 256);
    t.expect(HeadScreen::build(q4, pool) == nullptr, "and so are formats that are as small as the copy");
}

// The same for an 8-bit head, in the layout of the file and packed: the kernels of the full pass decide, whichever layout they read
DREX_TEST(screened_q8_head_is_exact, "core,strategy") {
    const HardwareProfile hw = HardwareProfile::probe_live();
    ThreadPool pool(hw);
    constexpr std::size_t V = 6000, K = 288, nb = K / 32, stride = nb * 34;
    std::mt19937 rng(11);
    std::normal_distribution<float> g(0.0f, 1.0f);
    aligned_vector<std::uint8_t> file(V * stride);
    std::vector<float> dense(V * K);
    for (std::size_t n = 0; n < V; ++n)
        for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* p = file.data() + n * stride + b * 34;
            const std::uint16_t d = f32_to_fp16(0.0005f * (1.0f + static_cast<float>(rng() % 8)));
            std::memcpy(p, &d, 2);
            for (std::size_t i = 0; i < 32; ++i) p[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(std::clamp(40.0f * g(rng), -127.0f, 127.0f)));
        }
    std::memcpy(file.data() + 900 * stride, file.data() + 17 * stride, stride);  // exact ties
    std::memcpy(file.data() + 5999 * stride, file.data() + 17 * stride, stride);
    std::memcpy(file.data() + 5000 * stride, file.data() + 18 * stride, stride); // almost equal
    file[5000 * stride + 2] ^= 1;
    std::memset(file.data() + 33 * stride, 0, stride);
    const QuantLinearWeight w(WeightFormat::GGUF_Q8_0, file.data(), V, K);
    for (std::size_t n = 0; n < V; ++n) ops::dequantize_row_to_f32(w, n, dense.data() + n * K);
    const auto screen = HeadScreen::build(w, pool);
    if (!t.expect(screen != nullptr, "built")) return;
    t.expect(screen->bytes() < file.size() * 3 / 4, "it is smaller than the weights");
    const LmHead head(w);
    RuntimePlanner planner(hw), full(hw);
    planner.set_head_screen(screen.get());
    aligned_vector<bf16> x(K);
    std::size_t wrong = 0, passes = 0, unscreened = 0, last = 0;
    const int rounds = 400;
    for (int r = 0; r < rounds; ++r) {
        const std::size_t aim = r % 4 == 0 ? 17 : r % 4 == 1 ? 18 : rng() % V;
        for (std::size_t k = 0; k < K; ++k) x[k] = bf16::from_float((r % 4 == 3 ? 0.0f : 40.0f * dense[aim * K + k]) + g(rng));
        const std::span<const bf16> in(x.data(), K);
        const std::size_t want = head.forward_argmax(in, full, pool), before = last;
        // Servers ask for batches, also with one request at work
        std::size_t served = V;
        head.forward_batch_argmax(mdspan2d<const bf16>(x.data(), 1, K), std::span<std::size_t>(&served, 1), planner, pool);
        const std::size_t rows = screen->last_rescored();
        wrong += head.forward_argmax(in, planner, pool) != want || served != want ? 1 : 0;
        last = screen->last_rescored();
        unscreened += rows != last && rows == before ? 1 : 0; // the count of the input before: the batch did not use the screen
        passes += last == 0 ? 1 : 0;
    }
    t.expect(unscreened == 0, std::to_string(unscreened) + " batches of one went through the whole matrix");
    t.expect(wrong == 0, std::to_string(wrong) + " wrong choices");
    t.expect(passes < rounds / 2, std::to_string(passes) + " of " + std::to_string(rounds) + " inputs needed the full pass");
}

DREX_TEST(joint_search_finds_interacting_optimum, "core,strategy") {
    // (1, 8, no prefetch) is best, but from (2, 4) changing only NR or only unroll is slower:
    // a one-parameter-at-a-time sweep stays at the incumbent.
    Sim sim;
    sim.cost = [](const CpuDtypeKernelPolicy& p) {
        const bool one = p.gemv_nr == 1, wide = p.gemv_k_unroll == 8;
        double s = one && wide ? 0.80 : (one || wide ? 1.10 : 1.00);
        if (p.gemv_prefetch_bytes > 0) s += 0.05;
        if (p.direct_bf16_act) s += 0.05;
        return s + 0.01 * static_cast<double>(p.gemv_nr);
    };
    const auto c = gemv_candidates(policy(2, 4));
    const auto r = sim.run(c);
    t.expect(r.completed && c[r.winner].policy == policy(1, 8), "joint optimum: " + c[r.winner].label);
    t.expect(r.gain > 0.15 && r.median_s[r.winner] < r.median_s[0], "gain is reported");
}

DREX_TEST(joint_search_finds_unpinned_optimum_under_noise, "core,strategy") {
    Sim sim;
    sim.noise = 0.02;
    sim.cost = [](const CpuDtypeKernelPolicy& p) {
        const bool best = p.gemv_nr == 4 && p.gemv_k_unroll == 8 && p.gemv_prefetch_hint == PrefetchHint::NTA &&
                          p.gemv_prefetch_bytes == 512 && !p.direct_bf16_act;
        return best ? 0.85 : 1.0;
    };
    const auto c = gemv_candidates(policy(2, 4));
    const auto r = sim.run(c);
    t.expect(c[r.winner].policy == policy(4, 8, PrefetchHint::NTA, 512), "winner: " + c[r.winner].label);
}

DREX_TEST(joint_search_keeps_incumbent_without_evidence, "core,strategy") {
    const auto c = gemv_candidates(policy(2, 4));
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        Sim sim;
        sim.noise = 0.02;
        sim.state = seed;
        sim.cost = [](const CpuDtypeKernelPolicy&) { return 1.0; };
        t.expect(sim.run(c).winner == 0, "equal kernels never replace the incumbent");
    }
    Sim small;
    small.cost = [&](const CpuDtypeKernelPolicy& p) { return p == c[0].policy ? 1.0 : 0.98; };
    t.expect(small.run(c).winner == 0, "2% is below the kernel margin");
}

DREX_TEST(joint_search_respects_budget_and_failures, "core,strategy") {
    const auto c = gemv_candidates(policy(2, 4));
    for (const double budget : {0.0, 0.5, 10.5, 60.0}) {
        Sim sim;
        sim.budget = budget;
        sim.cost = [](const CpuDtypeKernelPolicy& p) { return p.gemv_nr == 1 ? 0.5 : 1.0; };
        const auto r = sim.run(c);
        t.expect(sim.spent <= budget + 1.0, "at most the first, still unpredicted, trial may overrun");
        t.expect(r.completed || r.winner == 0, "an unfinished search keeps the incumbent");
    }
    Sim broken;
    broken.cost = [](const CpuDtypeKernelPolicy& p) {
        return p.gemv_nr == 1 ? std::numeric_limits<double>::quiet_NaN() : (p.gemv_nr == 8 ? 0.7 : 1.0);
    };
    const auto r = broken.run(c);
    t.expect(r.completed && c[r.winner].policy.gemv_nr == 8, "failing candidates are skipped");
    Sim dead;
    dead.cost = [](const CpuDtypeKernelPolicy&) { return -1.0; };
    t.expect(dead.run(c).winner == 0, "everything failing keeps the incumbent");
}

DREX_TEST(length_buckets, "core,strategy") {
    for (const std::size_t n : {1, 2, 3, 4}) t.expect(length_bucket(n) == n, "small batches stay exact");
    t.expect(length_bucket(0) == 1 && length_bucket(5) == 8 && length_bucket(8) == 8 && length_bucket(9) == 16 &&
                 length_bucket(8192) == 8192 && length_bucket(8193) == 16384,
             "powers of two");
    const std::size_t top = std::size_t{1} << (sizeof(std::size_t) * 8 - 1);
    t.expect(length_bucket(std::numeric_limits<std::size_t>::max()) == top, "no overflow");
}

DREX_TEST(workload_merges_shapes_and_weights_by_frequency, "core,strategy") {
    // Llama 3.2 1B F16 decode: 16 layers, fused Q+K+V, fused gate+up
    ModelWorkload w;
    w.architecture = "llama"; w.layers = 16; w.hidden = 2048;
    for (int layer = 0; layer < 16; ++layer) {
        w.add(shape("qkv", 3072, 2048, 1, 1));
        w.add(shape("attn_out", 2048, 2048, 1, 1));
        w.add(shape("ffn_gate_up", 8192, 2048, 2, 1));
        w.add(shape("ffn_down", 2048, 8192, 1, 1));
    }
    auto head = shape("lm_head", 128256, 2048, 1, 1);
    head.last_token_only = true;
    w.add(head);
    w.add(shape("absent", 0, 2048, 1, 1));
    t.expect(w.ops.size() == 5, "one entry per distinct shape");
    t.expect(w.ops[0].per_forward == 16, "frequency is accumulated");
    const double want = 16.0 * 2.0 * (3072.0 * 2048 + 2048.0 * 2048 + 2.0 * 8192 * 2048 + 2048.0 * 8192) + 2.0 * 128256 * 2048;
    t.near(w.decode_bytes(), want, 1.0, "bytes per token equal the weight bytes");
    t.expect(w.ops[w.by_cost()[0]].role == "ffn_gate_up", "the heaviest operator is tuned first");
    t.near(w.weighted_us([](const OperatorShape& o) { return o.role == "lm_head" ? 100.0 : 1.0; }), 164.0, 1e-9, "T_model");
    t.near(w.ops[0].flops_per_forward(8), 2.0 * 8 * 3072 * 2048 * 16, 1.0, "flops scale with tokens");
    t.near(w.ops[4].flops_per_forward(8), 2.0 * 128256 * 2048, 1.0, "the LM head sees one token");
}

DREX_TEST(fingerprints_and_keys, "core,strategy") {
    ModelWorkload a;
    a.architecture = "llama"; a.layers = 16;
    a.add(shape("qkv", 3072, 2048, 1, 16));
    ModelWorkload b = a;
    t.expect(workload_fingerprint(a) == workload_fingerprint(b), "stable");
    b.ops[0].role = "renamed";
    t.expect(workload_fingerprint(a) == workload_fingerprint(b), "labels do not matter");
    b.kv_dtype = "int8";
    t.expect(workload_fingerprint(a) != workload_fingerprint(b), "KV precision matters");
    b = a;
    b.ops[0].fmt = WeightFormat::GGUF_Q8_0;
    t.expect(workload_fingerprint(a) != workload_fingerprint(b), "weight format matters");
    t.expect(Fingerprint().add("ab").add("c").hex() != Fingerprint().add("a").add("bc").hex(), "field boundaries matter");

    const auto key = [](std::size_t prompt, std::uint8_t mask) {
        return strategy_key("0123456789abcdef", "fedcba9876543210", WorkloadClass::TextPrefill, prompt, 1, mask);
    };
    t.expect(StrategyStore::valid_key(key(1000, 7)), "keys are valid file names");
    t.expect(key(1000, 7) == key(1024, 7) && key(1000, 7) != key(1025, 7), "lengths share a bucket");
    t.expect(key(1000, 7) != key(1000, 1), "the device mask is part of the key");
}

namespace {

StrategyRecord sample_record() {
    StrategyRecord s;
    s.plan.placement = Placement::GpuPrefillCpuDecode;
    s.plan.backend = "vulkan";
    s.plan.gpu_layers = 16;
    s.plan.gpu_prefill_min_seq = 96;
    s.plan.steal_subchunks = 4;
    s.plan.kernels.push_back({WeightFormat::F16, 8192, 2048, true, policy(1, 8)});
    s.plan.kernels.push_back({WeightFormat::F16, 2048, 8192, true, policy(4, 4, PrefetchHint::NTA, 512)});
    s.status = Validation::Validated;
    s.hardware_fp = "hw"; s.model_fp = "model"; s.weight_dtype = "f16"; s.kv_dtype = "bf16";
    s.device_mask = 7;
    s.measured = {320.5, 79.25, 92.0};
    s.gain = 0.07; s.ci_low = 0.034; s.pairs = 10; s.windows = 2;
    s.created_utc = "2026-12-19T00:00:00Z";
    s.evidence.push_back({1, true, {100.0, 10.0, 11.0}, {90.0, 9.0, 10.0}});
    return s;
}

json::Value with_field(const json::Value& v, const std::string& key, std::optional<json::Value> x) {
    json::Object o = v.as_object();
    if (x) o[key] = std::move(*x);
    else o.erase(key);
    return json::Value(std::move(o));
}

} // namespace

DREX_TEST(strategy_record_round_trips, "core,strategy") {
    const StrategyRecord s = sample_record();
    const auto parsed = json::parse(json::dump(record_to_json(s)));
    if (!t.expect(static_cast<bool>(parsed), "serialized record parses")) return;
    const auto r = record_from_json(*parsed);
    if (!t.expect(static_cast<bool>(r), r ? "" : r.error().message)) return;
    t.expect(r->plan == s.plan, "plan and kernels are identical");
    t.expect(!parsed->get("measured_prompt") && !r->measured_prompt, "legacy records have no placement length");
    auto measured = s;
    measured.measured_prompt = 128;
    const auto current = record_from_json(record_to_json(measured));
    t.expect(current && current->measured_prompt == 128, "preserve placement length");
    t.expect(!record_from_json(with_field(*parsed, "measured_prompt", json::Value(-1))), "invalid placement length");
    t.expect(r->status == Validation::Validated && r->pairs == 10 && r->windows == 2 && r->gain == s.gain &&
                 r->ci_low == s.ci_low && r->measured.step_ms == s.measured.step_ms && r->created_utc == s.created_utc,
             "evidence is preserved");
    t.expect(r->rival == s.rival && r->evidence.size() == 1 && r->evidence[0].challenger_first &&
                 r->evidence[0].challenger.step_ms == 9.0, "an unfinished comparison can be continued");
    for (const auto& [value, name] : kPlacementNames) {
        StrategyPlan p;
        p.placement = value;
        if (p.uses_accelerator()) p.backend = "vulkan";
        const auto back = plan_from_json(plan_to_json(p));
        t.expect(back && *back == p, "placement " + std::string(name));
    }
}

DREX_TEST(strategy_record_rejects_damage, "core,strategy") {
    const json::Value good = record_to_json(sample_record());
    for (const auto& [key, value] : good.as_object()) {
        t.expect(!record_from_json(with_field(good, key, std::nullopt)), "missing " + key);
        const json::Value wrong = value.is_array() ? json::Value(std::string("x")) : json::Value(json::Array{});
        t.expect(!record_from_json(with_field(good, key, wrong)), "wrong type for " + key);
    }
    const json::Value plan = *good.get("plan");
    for (const auto& [key, value] : plan.as_object())
        t.expect(!plan_from_json(with_field(plan, key, std::nullopt)), "plan without " + key);
    t.expect(!plan_from_json(with_field(plan, "placement", json::Value(std::string("quantum")))), "unknown placement");
    t.expect(!plan_from_json(with_field(plan, "backend", json::Value(std::string()))), "accelerator plan needs a backend");
    t.expect(!plan_from_json(with_field(plan, "gpu_layers", json::Value(-1))), "negative count");

    const json::Value kernel = plan.get("kernels")->as_array()[0];
    const json::Value pol = *kernel.get("policy");
    const auto with_kernel = [&](const json::Value& k) {
        return plan_from_json(with_field(plan, "kernels", json::Value(json::Array{k})));
    };
    t.expect(static_cast<bool>(with_kernel(kernel)), "control: the unmodified kernel loads");
    t.expect(!with_kernel(with_field(kernel, "format", json::Value(static_cast<std::int64_t>(kNumWeightFormats)))), "format range");
    t.expect(!with_kernel(with_field(kernel, "n", json::Value(0))), "empty shape");
    t.expect(!with_kernel(with_field(kernel, "policy", with_field(pol, "gemv_nr", json::Value(0)))), "zero rows per kernel");
    t.expect(!with_kernel(with_field(kernel, "policy", with_field(pol, "gemv_prefetch_hint", json::Value(std::string("t9"))))),
             "unknown prefetch hint");
}

DREX_TEST(strategy_staleness_names_the_cause, "core,strategy") {
    StrategyRecord s = sample_record();
    const auto why = [&](const char* hw, const char* model, const char* dtype, const char* kv, std::uint8_t mask) {
        return stale_reason(s, hw, model, dtype, kv, mask);
    };
    t.expect(why("hw", "model", "f16", "bf16", 7).empty(), "matching record is usable");
    t.expect(why("hw2", "model", "f16", "bf16", 7) == "hardware or driver changed", "hardware");
    t.expect(why("hw", "model2", "f16", "bf16", 7) == "model changed", "model");
    t.expect(why("hw", "model", "q8_0", "bf16", 7) == "weight precision differs", "requested precision is respected");
    t.expect(why("hw", "model", "f16", "int8", 7) == "KV precision differs", "KV precision");
    t.expect(why("hw", "model", "f16", "bf16", 1) == "device mask differs", "device mask is authoritative");
    s.kernel_revision = kKernelRevision + 1;
    t.expect(why("hw", "model", "f16", "bf16", 7) == "kernel revision changed", "kernels");
}

namespace {

AcceleratorOption gpu_option(const char* backend, std::size_t free_mb) {
    AcceleratorOption a;
    a.backend = backend; a.physical_id = "gpu0"; a.free_bytes = free_mb << 20;
    a.supports_weights = a.supports_lm_head = a.supports_kv_dtype = a.supports_kv_export = true;
    return a;
}

PlanningInput laptop() {
    PlanningInput in;
    in.device_mask = 7; in.layers = 16;
    in.layer_bytes = 100ull << 20; in.lm_head_bytes = 500ull << 20;
    in.kv_bytes = 160ull << 20; in.workspace_bytes = 64ull << 20;
    in.accelerators = {gpu_option("vulkan", 4096), gpu_option("opencl", 4096)};
    return in;
}

std::string reason_for(const CandidateSet& s, const std::string& label) {
    for (const auto& r : s.rejected) if (r.label == label) return r.reason;
    return {};
}
bool has(const CandidateSet& s, const std::string& label) {
    for (const auto& c : s.feasible) if (c.label == label) return true;
    return false;
}

// Simulated model runs. Every trial takes one second of virtual time.
struct Bench {
    std::vector<TrialMetrics> truth;
    std::vector<bool>         correct;
    std::vector<std::string>  error;
    std::function<double(std::size_t i, std::uint32_t window, std::size_t n)> factor;
    double      clock = 0.0;
    std::size_t n     = 0;

    explicit Bench(std::vector<TrialMetrics> t) : truth(std::move(t)), correct(truth.size(), true), error(truth.size()) {}
    ValidationResult run(bool incumbent, double budget) {
        std::vector<StrategyCandidate> c(truth.size());
        for (std::size_t i = 0; i < c.size(); ++i) { c[i].label = std::to_string(i); c[i].plan.gpu_layers = i; }
        return validate_candidates(
            c, incumbent, budget,
            [&](std::size_t i, std::uint32_t w) {
                clock += 1.0;
                const double f = factor ? factor(i, w, n++) : 1.0;
                return TrialOutcome{{truth[i].first_ms * f, truth[i].step_ms * f, truth[i].step_p95_ms * f}, correct[i], error[i]};
            },
            [&] { return clock; });
    }
};

} // namespace

DREX_TEST(candidates_cover_every_allowed_placement, "core,strategy") {
    const auto s = generate_candidates(laptop());
    t.expect(has(s, "cpu") && has(s, "vulkan:0 resident") && has(s, "vulkan:0 prefill + cpu decode") &&
                 has(s, "opencl:0 resident") && has(s, "opencl:0 prefill + cpu decode"),
             "both APIs of one GPU are alternatives");
    t.expect(has(s, "vulkan:0 prefill + shared decode") && has(s, "opencl:0 prefill + shared decode"), "both decode variants");
    t.expect(s.feasible.size() == 7 && s.rejected.empty(), "nothing else, nothing dropped");
    for (const auto& c : s.feasible)
        t.expect(static_cast<bool>(plan_from_json(plan_to_json(c.plan))), "every generated plan can be stored: " + c.label);
}

DREX_TEST(candidate_rejections_are_explained, "core,strategy") {
    auto in = laptop();
    in.device_mask = kCpuBit;
    auto s = generate_candidates(in);
    t.expect(s.feasible.size() == 1 && !reason_for(s, "vulkan:0 all placements").empty(), "CPU-only mask");
    in.device_mask = kGpuBit;
    s = generate_candidates(in);
    t.expect(!has(s, "cpu") && has(s, "vulkan:0 resident") && !has(s, "vulkan:0 prefill + cpu decode"), "GPU-only mask");
    in.accelerators[0].supports_lm_head = false;
    t.expect(!has(generate_candidates(in), "vulkan:0 resident"), "a CPU LM head is not smuggled past the mask");

    in = laptop();
    in.accelerators[0].supports_weights = false;
    in.accelerators[1].supports_kv_export = false;
    s = generate_candidates(in);
    t.expect(!reason_for(s, "vulkan:0 all placements").empty(), "unsupported precision is refused, not converted");
    t.expect(!reason_for(s, "opencl:0 prefill + cpu decode").empty() && has(s, "opencl:0 resident"), "no KV export");

    in = laptop();
    in.accelerators = {gpu_option("vulkan", 1000)};
    s = generate_candidates(in);
    t.expect(!has(s, "vulkan:0 resident") && has(s, "vulkan:0 tiered"), "too large: tiered instead");
    for (const auto& c : s.feasible)
        if (c.plan.placement == Placement::Tiered) t.expect(c.plan.gpu_layers == 8, "(1000 - 64) / (100 + 10) MB = 8 layers");
    in.accelerators[0].bounded_trials = false;
    t.expect(generate_candidates(in).feasible.size() == 1, "unbounded backends wait for deep tuning");
    in.allow_unbounded = true;
    t.expect(generate_candidates(in).feasible.size() > 1, "deep tuning includes them");
}

DREX_TEST(empty_cache_selects_fastest_correct_candidate, "core,strategy") {
    Bench b({metrics_of(100, 10), metrics_of(60, 10), metrics_of(40, 10), metrics_of(10, 1)});
    b.correct[3] = false;
    auto r = b.run(false, 4.0);
    t.expect(r.selected == 2 && r.status == Validation::Provisional, "fastest correct candidate, provisional without pairs");
    t.expect(r.state[3] == CandidateState::Incorrect, "fast but wrong is refused");
    b.clock = 0.0;
    r = b.run(false, 100.0);
    t.expect(r.selected == 2 && r.status == Validation::Validated && r.decision.pairs >= 5, "validated with enough budget");
}

DREX_TEST(incumbent_is_replaced_only_by_evidence, "core,strategy") {
    Bench faster({metrics_of(100, 10), metrics_of(80, 9)});
    auto r = faster.run(true, 100.0);
    t.expect(r.selected == 1 && r.replaced_incumbent && r.status == Validation::Validated, "clear winner is promoted");
    Bench hurried({metrics_of(100, 10), metrics_of(80, 9)});
    r = hurried.run(true, 6.0);
    t.expect(r.selected == 0 && !r.replaced_incumbent && r.decision.verdict == PromotionVerdict::TooFewPairs,
             "out of time: the incumbent stays");
    Bench lucky({metrics_of(100, 10), metrics_of(100, 10)});
    lucky.factor = [](std::size_t i, std::uint32_t w, std::size_t) { return i == 1 && w == 0 ? 0.5 : 1.0; };
    t.expect(lucky.run(true, 100.0).selected == 0, "a lucky screening run is not reused as evidence");
    lucky.clock = 0.0;
    t.expect(lucky.run(false, 100.0).selected == 0, "nor does it win with an empty cache");
    Bench none({metrics_of(100, 10), metrics_of(50, 5)});
    r = none.run(true, 0.0);
    t.expect(r.selected == 0 && r.trials == 0 && !r.replaced_incumbent, "no budget: no trials, no change");
}

DREX_TEST(prefill_noise_does_not_decide_kernel_comparisons, "core,strategy") {
    // Same accelerator prefill, 8 % faster decode, and a prefill clock that is off by 40 %
    std::vector<StrategyCandidate> c(2);
    for (auto& x : c) { x.plan.placement = Placement::GpuPrefillCpuDecode; x.plan.backend = "vulkan"; x.plan.gpu_layers = 16; }
    c[1].plan.kernels.push_back({WeightFormat::F16, 8192, 2048, true, policy(1, 8)});
    t.expect(same_prefill(c[0].plan, c[1].plan), "single-token kernels do not change the accelerator prefill");
    double clock = 0.0;
    const auto r = validate_candidates(
        c, true, 100.0,
        [&](std::size_t i, std::uint32_t) {
            clock += 1.0;
            return TrialOutcome{i == 0 ? metrics_of(400, 80) : metrics_of(560, 73.6), true, {}};
        },
        [&] { return clock; });
    t.expect(r.selected == 1 && r.status == Validation::Validated, "the faster decode is recognized");
    auto other = c[1].plan;
    other.shared_decode = true;
    StrategyPlan stealing;
    stealing.steal_subchunks = 4;
    t.expect(!same_prefill(c[0].plan, other) && !same_prefill(StrategyPlan{}, stealing), "everything else keeps its own TTFT");
}

DREX_TEST(kernel_comparisons_alternate_inside_one_sequence, "core,strategy") {
    // Separate trials are useless here (the challenger always looks 9 % slower), the interleaved pairs are not
    std::vector<StrategyCandidate> c(2);
    c[1].plan.kernels.push_back({WeightFormat::F16, 8192, 2048, true, policy(1, 8)});
    for (const double step : {9.2, 10.1}) {
        double clock = 0.0;
        std::size_t pairs = 0, first = 0;
        const auto run = [&](std::size_t i, std::uint32_t w) {
            clock += 1.0;
            t.expect(w == 0, "separate trials only for screening");
            return TrialOutcome{i == 0 ? metrics_of(100, 10) : metrics_of(100, 10.9), true, {}};
        };
        const auto pair = [&](std::size_t, std::size_t, PairedTrial& p) {
            clock += 1.0;
            ++pairs;
            first += p.challenger_first ? 1 : 0;
            p.incumbent = metrics_of(100, 10);
            p.challenger = metrics_of(100, step);
            return TrialOutcome{{}, true, {}};
        };
        const auto r = validate_candidates(c, true, 100.0, run, [&] { return clock; }, {}, {}, true, pair);
        t.expect(pairs == 6 && first == 3 && r.pairs.size() == 6 && r.decision.windows == 2, "screening is no evidence, order alternates");
        t.expect(r.selected == (step < 10.0 ? 1u : 0u) && r.status == Validation::Validated, "the pairs decide");
    }
    double clock = 0.0;
    const auto r = validate_candidates(
        c, true, 100.0,
        [&](std::size_t, std::uint32_t) { clock += 1.0; return TrialOutcome{metrics_of(100, 10), true, {}}; },
        [&] { return clock; }, {}, {}, true,
        [&](std::size_t, std::size_t, PairedTrial&) { return TrialOutcome{{}, false, "device lost"}; });
    t.expect(r.selected == 0 && r.state[1] == CandidateState::Failed, "a failing pair keeps the incumbent");
}

DREX_TEST(close_screening_results_get_paired_trials, "core,strategy") {
    // The better strategy looks 5 % worse in its single screening trial
    Bench b({metrics_of(100, 10), metrics_of(94, 9.4)});
    b.factor = [](std::size_t i, std::uint32_t w, std::size_t) { return i == 1 && w == 0 ? 1.12 : 1.0; };
    t.expect(b.run(true, 100.0).selected == 1, "one unlucky sample does not rule it out");
    Bench slow({metrics_of(100, 10), metrics_of(130, 13)});
    const auto r = slow.run(true, 100.0);
    t.expect(r.selected == 0 && r.trials == 2 && r.challenger == r.reference, "a clear loss costs no paired trials");
}

DREX_TEST(a_trial_stopped_at_the_deadline_is_not_a_failure, "core,strategy") {
    std::vector<StrategyCandidate> c(2);
    c[1].plan.steal_subchunks = 4;
    double clock = 0.0;
    const auto r = validate_candidates(
        c, true, 3.0,
        [&](std::size_t i, std::uint32_t) {
            clock += i == 0 ? 1.0 : 2.0;
            TrialOutcome o{metrics_of(100, 10), true, {}};
            o.out_of_time = i == 1;
            return o;
        },
        [&] { return clock; });
    t.expect(r.selected == 0 && r.state[1] == CandidateState::NoTimeLeft, "it is tried again at another start");
}

DREX_TEST(an_accelerator_reload_needs_spare_time, "core,strategy") {
    std::vector<StrategyCandidate> c(3);
    for (auto& x : c) { x.plan.placement = Placement::GpuPrefillCpuDecode; x.plan.backend = "vulkan"; x.plan.gpu_layers = 16; }
    c[1].plan.placement = Placement::GpuResident;
    c[2].plan.shared_decode = true;
    const auto run = [&](double budget) {
        double clock = 0.0;
        return validate_candidates(
            c, true, budget,
            [&](std::size_t i, std::uint32_t) { clock += 1.0; return TrialOutcome{metrics_of(i ? 200 : 100, i ? 20 : 10), true, {}}; },
            [&] { return clock; });
    };
    auto r = run(2.5);
    t.expect(r.state[1] == CandidateState::NoTimeLeft && r.state[2] == CandidateState::Measured, "only the one without an upload fits");
    r = run(3.5);
    t.expect(r.state[1] == CandidateState::Measured && r.state[2] == CandidateState::Measured, "with room both run");
}
DREX_TEST(evidence_accumulates_when_a_start_only_fits_two_trials, "core,strategy") {
    // Slow model: no start has room for a separate pair, so the two trials of each start must count
    std::vector<StrategyCandidate> c(2);
    c[1].plan.steal_subchunks = 4;
    ValidationResult r;
    int starts = 0;
    for (bool resume = false; starts < 8 && r.status != Validation::Validated; resume = true, ++starts) {
        double clock = 0.0;
        r = validate_candidates(
            c, false, 2.5,
            [&](std::size_t i, std::uint32_t) {
                clock += 1.0;
                return TrialOutcome{i == 0 ? metrics_of(100, 10) : metrics_of(95, 9), true, {}};
            },
            [&] { return clock; }, {}, r.pairs, resume);
    }
    t.expect(r.selected == 1 && r.status == Validation::Validated && starts == 6, "one pair per start, five needed");
}

DREX_TEST(noisy_tail_latency_asks_for_more_pairs, "core,strategy") {
    std::vector<PairedTrial> p;
    const auto add = [&](double p95) {
        const auto n = static_cast<std::uint32_t>(p.size());
        p.push_back({n / 3 + 1, n % 2 == 1, {100, 10, 12}, {95, 9.4, p95}});
    };
    for (const double x : {15.0, 11.0, 14.0, 11.5, 13.5}) add(x);
    auto d = decide_promotion(p);
    t.expect(d.verdict == PromotionVerdict::P95Regressed && needs_more_pairs(d), "three unlucky tails do not settle it");
    for (const double x : {11.0, 11.2, 11.4}) add(x);
    t.expect(decide_promotion(p).promote(), "more samples do");
    p.clear();
    for (int i = 0; i < 20; ++i) add(15.0);
    d = decide_promotion(p);
    t.expect(!d.promote() && !needs_more_pairs(d), "a real tail regression is refused after a bounded number of pairs");
    for (auto& x : p) x.challenger = {100, 10, 12};
    p.resize(6);
    t.expect(!needs_more_pairs(decide_promotion(p)), "no gain: enough evidence, no extension");
    p.clear();
    for (const double first : {92.0, 107.0, 93.0, 94.0, 108.0, 94.0}) {
        add(11.0);
        p.back().challenger = {first, 10, 12};
    }
    d = decide_promotion(p);
    t.expect(d.verdict == PromotionVerdict::NotSignificant && needs_more_pairs(d), "a good but uncertain gain is not a loss yet");
}

DREX_TEST(validation_survives_failing_strategies, "core,strategy") {
    Bench b({metrics_of(100, 10), metrics_of(90, 9), metrics_of(50, 5)});
    b.error[0] = "device lost";
    b.error[2] = "out of memory";
    const auto r = b.run(true, 100.0);
    t.expect(r.selected == 1 && r.replaced_incumbent, "a broken incumbent falls back to a working strategy");
    t.expect(r.state[0] == CandidateState::Failed && r.error[2] == "out of memory", "failures are reported");
    Bench late({metrics_of(100, 10), metrics_of(80, 8)});
    late.factor = [](std::size_t i, std::uint32_t w, std::size_t) {
        return i == 1 && w == 2 ? std::numeric_limits<double>::quiet_NaN() : 1.0;
    };
    t.expect(late.run(true, 100.0).selected == 0, "a challenger that fails later is dropped");
    Bench all({metrics_of(100, 10), metrics_of(80, 8)});
    all.error = {"lost", "lost"};
    t.expect(all.run(true, 100.0).selected == 0, "nothing works: no strategy is claimed to be better");
}

DREX_TEST(provisional_winner_is_settled_across_starts, "core,strategy") {
    // Each start fits two screening trials and two pairs: too few alone, enough after two starts
    const auto start = [](double step, std::vector<PairedTrial> prior) {
        std::vector<StrategyCandidate> c(2);
        c[0].label = "reference";
        c[1].label = "winner";
        c[1].plan.steal_subchunks = 4;
        double clock = 0.0;
        return validate_candidates(
            c, false, 6.0,
            [&](std::size_t i, std::uint32_t) {
                clock += 1.0;
                return TrialOutcome{i == 0 ? metrics_of(100, 10) : metrics_of(95, step), true, {}};
            },
            [&] { return clock; }, {}, std::move(prior));
    };
    auto r = start(9.0, {});
    t.expect(r.selected == 1 && r.status == Validation::Provisional && r.pairs.size() == 2, "first start: provisional");
    r = start(9.0, r.pairs);
    t.expect(r.selected == 1 && r.status == Validation::Validated && r.pairs.size() == 5 && r.decision.windows == 2,
             "second start: validated with the evidence of both");

    r = start(9.0, {});
    for (int i = 0; i < 3 && r.status != Validation::Validated; ++i) r = start(10.6, r.pairs);
    t.expect(r.selected == 0 && r.status == Validation::Validated, "an advantage that does not repeat returns to the reference");
}

DREX_TEST(roofline_separates_ceiling_prediction_and_measurement, "core,strategy") {
    const DeviceRates cpu{100.0, 40.0, 80.0, 25.0}, gpu{800.0, 20.0, 400.0, 16.0};
    // 2.5 GB streamed for one token: bandwidth bound
    auto e = estimate_sequential("decode", {{{"cpu", 2.5e9, 2.5e9, 0.0}, cpu}}, 125.0);
    t.expect(e.valid() && !e.compute_bound, "memory bound");
    t.near(e.intensity, 1.0, 1e-12, "flops per byte");
    t.near(e.ceiling_ms, 62.5, 1e-9, "peak bandwidth");
    t.near(e.predicted_ms, 100.0, 1e-9, "sustained bandwidth");
    t.near(e.efficiency(), 0.5, 1e-12, "against the ceiling");
    t.near(e.unexplained_ms(), 25.0, 1e-9, "beyond the prediction");
    // Accelerator layers, then the CPU output layer
    e = estimate_sequential("prefill", {{{"vulkan", 4e11, 2e9, 0.5}, gpu}, {{"cpu", 5e8, 5e8, 0.0}, cpu}}, 900.0);
    t.expect(e.compute_bound && e.device == "vulkan + cpu", "the long part decides");
    t.near(e.ceiling_ms, 500.0 + 12.5, 1e-9, "parts add up");
    t.near(e.predicted_ms, 1000.0 + 0.5 + 20.0, 1e-9, "with the launch overhead");
    e = estimate_sequential("decode", {{{"cpu", 2.5e9, 2.5e9, 0.0}, cpu}}, 50.0);
    t.expect(e.above_ceiling() && e.efficiency() > 1.2, "faster than the ceiling is flagged, not capped");
    e = estimate_sequential("decode", {{{"cpu", 1.0, 1.0, 0.0}, cpu}, {{"gpu", 1.0, 1.0, 0.0}, DeviceRates{}}}, 50.0);
    t.expect(!e.valid(), "an unknown rate is not guessed");
}

DREX_TEST(monitor_reports_lasting_slowdowns_only, "core,strategy") {
    const auto window = [](RuntimePerformanceMonitor& m, double ms, std::size_t kv = 200) {
        for (std::size_t i = 0; i < RuntimePerformanceMonitor::kDecodeWindow; ++i) m.on_decode(kv, ms);
    };
    RuntimePerformanceMonitor m;
    for (const double ms : {10.0, 12.0, 12.0, 10.0, 12.0, 12.0}) window(m, ms);
    t.expect(!m.drifted(), "two slow windows are transient");
    window(m, 12.0);
    t.expect(m.drifted() && m.reason().find("its baseline") != std::string::npos, "three are drift: " + m.reason());

    RuntimePerformanceMonitor slow; // the machine was already slow when the baseline was taken
    slow.expect_decode(129, 10.0);
    window(slow, 12.0); window(slow, 12.0);
    t.expect(!slow.drifted(), "two windows");
    window(slow, 12.0);
    t.expect(slow.drifted() && slow.reason().find("selected for") != std::string::npos, "deviation: " + slow.reason());
    RuntimePerformanceMonitor fine;
    fine.expect_decode(129, 10.0);
    for (int i = 0; i < 4; ++i) { window(fine, 11.2); window(fine, 14.0, 3000); }
    t.expect(!fine.drifted(), "within 15 %, and other context lengths have no expectation");
}

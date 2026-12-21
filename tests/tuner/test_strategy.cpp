#include "drex/profiler/workload.hpp"
// Adaptive strategy foundations: JSON writer, per-shape kernel policies and the promotion rules.
// Everything here is synthetic and deterministic (no timing, no devices, no model files).
#include "framework/drex_test.hpp"
#include "drex/planner/backend_select.hpp"
#include "drex/kernels/gpu/cuda/cuda_tuning.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/planner/planner.hpp"
#include "drex/tuner/promotion.hpp"
#include "drex/tuner/strategy_optimizer.hpp"
#include "drex/common/json_write.hpp"
#include "drex/execution/perf_monitor.hpp"
#include "drex/tuner/strategy_store.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifdef near
#undef near
#endif

using namespace drex;
using namespace drex::strategy;

namespace {

TrialMetrics metrics(double first, double step, double p95 = 0.0) { return {first, step, p95}; }

// `gains[w][i]`: relative latency reduction of the challenger, applied to both metrics
std::vector<PairedTrial> trials(const std::vector<std::vector<double>>& gains) {
    std::vector<PairedTrial> out;
    for (std::size_t w = 0; w < gains.size(); ++w)
        for (const double g : gains[w])
            out.push_back({static_cast<std::uint32_t>(w), out.size() % 2 == 1, metrics(100, 10, 12),
                           metrics(100 * (1 - g), 10 * (1 - g), 12 * (1 - g))});
    return out;
}

} // namespace

DREX_TEST(json_writer_round_trips, "core,strategy") {
    json::Object o;
    o["text"]   = json::Value(std::string("q\"b\\n\n\x01 \xC3\xA9"));
    o["int"]    = json::Value(std::int64_t{-9007199254740993});
    o["third"]  = json::Value(1.0 / 3.0);
    o["whole"]  = json::Value(4.0);
    o["nan"]    = json::Value(std::numeric_limits<double>::quiet_NaN());
    o["list"]   = json::Value(json::Array{json::Value(true), json::Value(nullptr), json::Value(json::Array{})});
    o["object"] = json::Value(json::Object{});
    for (const int indent : {2, -1}) {
        const std::string s = json::dump(json::Value(o), indent);
        if (indent < 0) t.expect(s.find('\n') == std::string::npos, "compact output is a single line");
        const auto r = json::parse(s);
        if (!t.expect(static_cast<bool>(r), "writer output parses")) return;
        t.expect(r->get("text")->as_string() == o["text"].as_string(), "string escapes");
        t.expect(r->get("int")->as_int() == -9007199254740993, "int64 is exact");
        t.expect(r->get("third")->as_double() == 1.0 / 3.0, "double is exact");
        t.expect(r->get("whole")->is_double(), "whole-valued double stays a double");
        t.expect(r->get("nan")->is_null(), "non-finite becomes null (unknown)");
        t.expect(r->get("list")->as_array().size() == 3 && r->get("object")->is_object(), "containers");
        t.expect(json::dump(*r, indent) == s, "output is stable");
    }
}

DREX_TEST(k_unroll_is_independent_for_aliased_rows, "core,strategy") {
    HardwareProfile hw;
    hw.l1d_way_bytes = 4096;
    auto& pol = hw.ensure_dtype("f16", 2.0).cpu;
    pol.tuned = true;
    pol.gemv_k_unroll = 4;
    pol.gemv_k_unroll_aliased = 0;
    const auto unroll = [](const HardwareProfile& p, std::size_t k) {
        return RuntimePlanner(p).plan_linear_for_format(1, 1024, k, WeightFormat::F16, k * 2).k_unroll;
    };
    t.expect(unroll(hw, 2048) == 4 && unroll(hw, 1536) == 4, "0 shares one unroll (v6 behaviour)");
    pol.gemv_k_unroll_aliased = 8;
    t.expect(unroll(hw, 2048) == 8 && unroll(hw, 1536) == 4, "strides use their own unroll");

    const auto path = std::filesystem::temp_directory_path() / "drex_strategy_unroll.json";
    if (!t.expect(static_cast<bool>(hw.save_json(path)), "save")) return;
    const auto saved = HardwareProfile::load_json(path);
    if (t.expect(static_cast<bool>(saved), "load"))
        t.expect(unroll(*saved, 2048) == 8 && unroll(*saved, 1536) == 4, "aliased unroll round-trips");
    {
        std::ofstream f(path);
        f << R"({"profile_schema_version":6,"dtype_rooflines":[{"dtype":"f16","cpu_policy":)"
             R"({"tuned":true,"gemv_k_unroll":2}}]})";
    }
    const auto v6 = HardwareProfile::load_json(path);
    std::filesystem::remove(path);
    if (t.expect(static_cast<bool>(v6), "load v6"))
        t.expect(v6->cpu_policy("f16").k_unroll_for(true) == 2, "a v6 profile keeps its shared unroll");
}

DREX_TEST(archived_a100_gemm_choices_remain_candidates, "core,strategy") {
    using namespace hal::cuda_tuning;
    const auto root = std::filesystem::path(DREX_TESTS_SOURCE_DIR).parent_path();
    std::ifstream input(root / "benchmarks" / "reports" / "a100_vs_vllm" / "report.json", std::ios::binary);
    const auto report = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
    if (!t.expect(report && report->get("dynamic_kernel_selections"), "read archived CUDA results")) return;
    std::size_t count = 0;
    for (const auto& [model, rows] : report->get("dynamic_kernel_selections")->as_object()) {
        for (const auto& [length, shapes] : rows.get("gemm")->as_object()) {
            for (const auto& [op, entry] : shapes.as_object()) {
                const auto& label = entry.get("kernel")->as_string();
                const bool bf16 = !label.starts_with("dequant+");
                const auto ids = algorithms(bf16);
                bool found = false;
                for (int id : ids)
                    found |= label == std::string(bf16 ? "cublas" : "dequant+cublas") + "(id=" + std::to_string(id) + ")";
                for (int id = 0; id < lt_limit(bf16); ++id)
                    found |= label == std::string(bf16 ? "cublasLt" : "dequant+cublasLt") + "(id=" + std::to_string(id) + ")";
                t.expect(found, model + " " + length + " " + op + " " + label);
                ++count;
            }
        }
    }
    t.expect(count >= 91, "all three archived models and all prompt buckets checked");
    KernelRace race{2};
    t.expect(race.leads(10.0, 1) && race.leads(10.01, 2), "re-measured incumbent wins a near tie");
    t.expect(!race.leads(1e12, 2) && race.leads(9.0, 3), "failed launch excluded and faster challenger wins");
}

DREX_TEST(archived_profiles_preserve_cpu_and_accelerator_paths, "core,strategy") {
    const auto root = std::filesystem::path(DREX_TESTS_SOURCE_DIR).parent_path();
    for (const bool cuda : {true, false}) {
        const auto hw = HardwareProfile::load_json(root / "benchmarks" / "profiles" / (cuda ? "a100.json" : "i7-1165g7.json"));
        if (!t.expect(bool(hw), "load hardware profile")) return;
        RuntimePlanner planner(*hw);
        const auto formats = cuda ? std::vector{WeightFormat::BF16, WeightFormat::GGUF_Q8_0,
                                               WeightFormat::GGUF_Q4_K, WeightFormat::GGUF_Q6_K}
                                  : std::vector{WeightFormat::F16, WeightFormat::GGUF_Q8_0, WeightFormat::GGUF_Q4_0};
        for (auto fmt : formats) {
            if (!cuda) {
                const auto& policy = planner.policy_for(fmt, 1, 2048, 2048);
                const auto& original = hw->cpu_policy(weight_format_profile_key(fmt));
                t.expect(policy.tuned && policy.gemv_nr == original.gemv_nr &&
                         policy.k_unroll_for(true) == original.k_unroll_for(true), "profile CPU policy survives");
            }
            PlanningInput in;
            in.device_mask = cuda ? kGpuBit : kGpuBit | kCpuBit;
            in.layers = 24;
            in.allow_unbounded = true;
            for (const auto& ap : hw->accelerators) {
                const auto kind = ap.caps.backend;
                if (!ap.caps.available || !hal::has_resident_engine(kind)) continue;
                AcceleratorOption o;
                o.backend = hal::backend_kind_name(kind);
                o.supports_weights = o.supports_lm_head = hal::resident_format_supported(kind, fmt, 2048);
                o.supports_kv_dtype = true;
                o.supports_kv_export = hal::resident_exports_kv(kind);
                o.bounded_trials = false;
                in.accelerators.push_back(o);
            }
            const auto candidates = generate_candidates(in);
            const auto has = [&](Placement p, std::string_view backend) {
                return std::any_of(candidates.feasible.begin(), candidates.feasible.end(), [&](const auto& c) {
                    return c.plan.placement == p && c.plan.backend == backend;
                });
            };
            if (cuda) t.expect(has(Placement::GpuResident, "cuda"), "A100 resident path");
            else t.expect(has(Placement::CpuOnly, "") && has(Placement::GpuResident, "opencl") &&
                          has(Placement::GpuResident, "vulkan") && has(Placement::GpuPrefillCpuDecode, "vulkan"),
                          "i7 and Xe CPU, resident and hybrid candidates");
        }
    }
}

DREX_TEST(measurements_report_median_and_spread, "core,strategy") {
    const Measurement m = Measurement::of({10.0, 30.0, 11.0, 9.0, 10.0, 0.0, std::numeric_limits<double>::quiet_NaN()});
    t.expect(m.samples == 5 && m.median == 10.0 && m.burst == 30.0, "one outlier moves the burst, not the median");
    t.near(m.dispersion, 0.1, 1e-12, "median absolute deviation");
    t.expect(!Measurement::of({}).valid(), "no samples is not a zero rate");
}

DREX_TEST(one_gpu_behind_several_apis_is_one_device, "core,strategy") {
    const auto caps = [](hal::DeviceClass cls, hal::BackendKind api, std::uint32_t index, const char* name, bool up = true) {
        hal::AcceleratorCaps c;
        c.device_class = cls; c.backend = api; c.device_index = index; c.name = name; c.available = up;
        return c;
    };
    using hal::BackendKind;
    using hal::DeviceClass;
    const auto d = group_physical_devices("GenuineIntel", "CPU", {
        caps(DeviceClass::GPU, BackendKind::Vulkan, 0, "Intel(R) Iris(R) Xe Graphics"),
        caps(DeviceClass::GPU, BackendKind::OpenVino, 0, "Intel(R) Iris(R) Xe Graphics (iGPU)"),
        caps(DeviceClass::GPU, BackendKind::DirectML, 0, "Intel(R) Iris(R) Xe Graphics [DirectML FP16]"),
        caps(DeviceClass::GPU, BackendKind::CUDA, 0, "RTX 4090"),
        caps(DeviceClass::GPU, BackendKind::CUDA, 1, "RTX 4090"),
        caps(DeviceClass::NPU, BackendKind::OpenVino, 0, "AI Boost"),
        caps(DeviceClass::GPU, BackendKind::Vulkan, 1, "gone", false)});
    if (!t.expect(d.size() == 5, "cpu, one shared gpu, two equal gpus, npu")) return;
    t.expect(d[1].backends == std::vector<std::string>{"vulkan:0", "openvino:0", "directml:0"}, "all APIs on the same device");
    t.expect(d[2].id == "gpu/rtx-4090/0" && d[3].id == "gpu/rtx-4090/1", "equal cards stay apart");
}

DREX_TEST(schema_v7_round_trips_and_v6_stays_unknown, "core,strategy") {
    HardwareProfile hw;
    hw.physical_devices = group_physical_devices("V", "Some CPU", {});
    CeilingRecord ok;
    ok.device = hw.physical_devices[0].id; ok.backend = "cpu"; ok.kind = "memory"; ok.pattern = "sequential"; ok.level = "dram";
    ok.threads = 4; ok.working_set = 48u << 20; ok.unit = "GB/s"; ok.value = Measurement::of({40.0, 41.5, 42.0});
    CeilingRecord bad = ok;
    bad.backend = "directml"; bad.supported = false; bad.reason = "no \"quantized\" path"; bad.value = {};
    hw.ceilings = {ok, bad};
    const auto path = std::filesystem::temp_directory_path() / "drex_schema_v7.json";
    if (!t.expect(static_cast<bool>(hw.save_json(path)), "save")) return;
    const auto v7 = HardwareProfile::load_json(path);
    if (t.expect(v7 && v7->ceilings.size() == 2 && v7->physical_devices.size() == 1, "load")) {
        t.expect(v7->profile_schema_version == 7, "version");
        const auto& a = v7->ceilings[0];
        t.expect(a.value.median == 41.5 && a.value.burst == 42.0 && a.value.samples == 3 && a.threads == 4 && a.working_set == (48u << 20),
                 "the evidence survives");
        const auto& b = v7->ceilings[1];
        t.expect(!b.supported && b.reason == bad.reason && !b.value.valid(), "unsupported keeps its reason");
        t.expect(v7->best_read_gbps("cpu", "dram") == 42.0 && v7->best_read_gbps("directml", "dram") == 0.0, "lookup");
    }
    { std::ofstream f(path); f << R"({"profile_schema_version":6,"mem_bw_gbps":31.5})"; }
    const auto v6 = HardwareProfile::load_json(path);
    std::filesystem::remove(path);
    if (t.expect(static_cast<bool>(v6), "a v6 file loads"))
        t.expect(v6->mem_bw_gbps == 31.5 && v6->ceilings.empty() && v6->physical_devices.empty(), "missing sections stay unknown");
}

DREX_TEST(shape_policy_threads_override_the_bandwidth_model, "core,strategy") {
    // Three cores already saturate the modelled DRAM bandwidth, so the model stops there
    HardwareProfile hw;
    hw.physical_cores = hw.optimal_gemv_threads = 4;
    hw.l3_bytes = 12u << 20;
    hw.mem_bw_gbps = 31.3;
    hw.threadpool.barrier_latency_us = 0.6;
    hw.threadpool.single_core_gbps = 11.9;
    RuntimePlanner planner(hw);
    const std::size_t N = 8192, K = 2048;
    const auto threads = [&] { return planner.plan_linear_for_format(1, N, K, WeightFormat::GGUF_Q8_0, K * 34 / 32).num_threads; };
    t.expect(threads() == 3, "model choice");
    CpuDtypeKernelPolicy pol = planner.policy(WeightFormat::GGUF_Q8_0);
    for (const std::size_t n : {4, 2}) {
        pol.gemv_threads = n;
        t.expect(planner.set_shape_policy(WeightFormat::GGUF_Q8_0, N, K, true, pol) && threads() == n, "measured choice, up or down");
    }
    pol.gemv_threads = 64;
    t.expect(planner.set_shape_policy(WeightFormat::GGUF_Q8_0, N, K, true, pol) && threads() == 4, "never more than the cores");
    hw.user_thread_limit = 2;
    RuntimePlanner limited(hw);
    t.expect(limited.set_shape_policy(WeightFormat::GGUF_Q8_0, N, K, true, pol) &&
                 limited.plan_linear_for_format(1, N, K, WeightFormat::GGUF_Q8_0, K * 34 / 32).num_threads == 2,
             "DREX_THREADS also limits a stored strategy");
}

DREX_TEST(shape_policies_override_only_their_shape, "core,strategy") {
    HardwareProfile hw;
    hw.l1d_way_bytes = 4096;
    RuntimePlanner planner(hw);
    const auto nr = [&](std::size_t m, std::size_t n, std::size_t k) {
        return planner.plan_linear_for_format(m, n, k, WeightFormat::F16, k * 2).nr;
    };
    const std::size_t base_single = nr(1, 2048, 8192), base_batched = nr(8, 2048, 8192);

    CpuDtypeKernelPolicy pol = planner.policy(WeightFormat::F16);
    pol.tuned = true;
    pol.gemv_nr = pol.gemv_nr_aliased = base_single + 1;
    t.expect(planner.set_shape_policy(WeightFormat::F16, 2048, 8192, true, pol), "install");
    t.expect(nr(1, 2048, 8192) == base_single + 1, "exact shape uses its policy");
    t.expect(nr(8, 2048, 8192) == base_batched, "batched phase is unaffected");
    t.expect(nr(1, 8192, 2048) == base_single, "transposed shape is unaffected");
    pol.gemv_nr_aliased = base_single + 2;
    t.expect(planner.set_shape_policy(WeightFormat::F16, 2048, 8192, true, pol) && planner.shape_policy_count() == 1 &&
                 nr(1, 2048, 8192) == base_single + 2,
             "reinstalling replaces the entry");

    // Fill the table: every entry stays reachable, and overflow is refused without side effects
    planner.clear_shape_policies();
    t.expect(nr(1, 2048, 8192) == base_single, "clear restores the format policy");
    for (std::size_t i = 0; i < RuntimePlanner::kMaxShapePolicies; ++i) {
        pol.gemm_mc = 1000 + i;
        t.expect(planner.set_shape_policy(WeightFormat::F16, 512 * (i + 1), 2048, true, pol), "fill");
    }
    t.expect(!planner.set_shape_policy(WeightFormat::F16, 7, 7, true, pol), "a full table refuses new shapes");
    bool all = true;
    for (std::size_t i = 0; i < RuntimePlanner::kMaxShapePolicies; ++i)
        all = all && planner.policy_for(WeightFormat::F16, 1, 512 * (i + 1), 2048).gemm_mc == 1000 + i;
    t.expect(all, "all installed shapes resolve");
    t.expect(planner.policy_for(WeightFormat::F16, 1, 7, 7) == planner.policy(WeightFormat::F16), "unknown shape falls back");
}

DREX_TEST(promotion_accepts_consistent_gain, "core,strategy") {
    const auto in = trials({{0.06, 0.05, 0.07}, {0.05, 0.06, 0.05}});
    const auto d = decide_promotion(in);
    t.expect(d.promote(), promotion_verdict_name(d.verdict));
    t.near(d.median_gain, 0.055, 1e-9, "median gain");
    t.expect(d.ci_low > 0.0 && d.ci_low <= d.median_gain && d.median_gain <= d.ci_high, "interval brackets the median");
    const auto again = decide_promotion(in);
    t.expect(again.ci_low == d.ci_low && again.ci_high == d.ci_high, "deterministic");
}

DREX_TEST(promotion_rejects_weak_evidence, "core,strategy") {
    const auto verdict = [](const std::vector<PairedTrial>& v) { return decide_promotion(v).verdict; };
    t.expect(verdict({}) == PromotionVerdict::TooFewPairs, "no evidence");
    t.expect(verdict(trials({{0.1, 0.1}, {0.1, 0.1}})) == PromotionVerdict::TooFewPairs, "four pairs");
    t.expect(verdict(trials({{0.1, 0.1, 0.1, 0.1, 0.1, 0.1}})) == PromotionVerdict::TooFewWindows, "one window");
    t.expect(verdict(trials({{0.01, 0.01, 0.01}, {0.01, 0.01, 0.01}})) == PromotionVerdict::GainTooSmall, "1% gain");
    t.expect(verdict(trials({{0.2, 0.2, 0.2, 0.2}, {-0.01, -0.01, -0.01}})) == PromotionVerdict::WindowNotPositive,
             "one window got slower");
    t.expect(verdict(trials({{0.30, -0.20, 0.03, 0.25}, {-0.15, 0.06, 0.30, -0.02}})) == PromotionVerdict::NotSignificant,
             "noisy gain");

    auto one_order = trials({{0.1, 0.1, 0.1}, {0.1, 0.1, 0.1}});
    for (auto& p : one_order) p.challenger_first = false;
    t.expect(verdict(one_order) == PromotionVerdict::OrderNotAlternated, "incumbent always measured first");

    auto broken = trials({{0.1, 0.1, 0.1}, {0.1, 0.1, 0.1}});
    broken[2].challenger.step_ms = std::numeric_limits<double>::quiet_NaN();
    t.expect(verdict(broken) == PromotionVerdict::InvalidSamples, "NaN sample");
}

DREX_TEST(promotion_rejects_single_metric_regressions, "core,strategy") {
    const auto with = [](TrialMetrics c) {
        auto v = trials({{0, 0, 0}, {0, 0, 0}});
        for (auto& p : v) p.challenger = c;
        return decide_promotion(v).verdict;
    };
    t.expect(with(metrics(106, 7, 12)) == PromotionVerdict::FirstRegressed, "TTFT +6%");
    t.expect(with(metrics(50, 10.6, 12)) == PromotionVerdict::StepRegressed, "ITL +6%");
    t.expect(with(metrics(80, 9, 12.8)) == PromotionVerdict::P95Regressed, "p95 ITL +6.7%");
    t.expect(with(metrics(104, 8, 12.4)) == PromotionVerdict::Promote, "regressions within 5% are allowed");
}

namespace {

struct TempStore {
    std::filesystem::path root;
    explicit TempStore(const char* name) : root(std::filesystem::temp_directory_path() / name) { wipe(); }
    ~TempStore() { wipe(); }
    void wipe() const { std::error_code ec; std::filesystem::remove_all(root, ec); }
};

json::Value plan(int id) {
    json::Object o;
    o["id"] = json::Value(id);
    return json::Value(std::move(o));
}
std::int64_t id_of(const std::optional<json::Value>& v) {
    const auto* x = v ? v->get("id") : nullptr;
    return x ? x->as_int(-1) : -1;
}

} // namespace

DREX_TEST(store_promotes_and_rolls_back, "core,strategy") {
    TempStore tmp("drex_store_rollback_test");
    StrategyStore store(tmp.root);
    t.expect(id_of(store.load("k").active) == -1, "empty cache is a miss");
    t.expect(static_cast<bool>(store.promote("k", plan(1), 0)), "first winner");
    t.expect(static_cast<bool>(store.promote("k", plan(2), 1)), "second winner");
    auto rec = store.load("k");
    t.expect(id_of(rec.active) == 2 && id_of(rec.previous) == 1 && rec.revision == 2, "previous winner is kept");
    t.expect(!store.promote("k", plan(3), 1), "a decision based on an outdated winner is refused");
    t.expect(id_of(store.load("k").active) == 2, "refused write changes nothing");
    t.expect(static_cast<bool>(store.rollback("k")), "rollback");
    t.expect(id_of(store.load("k").active) == 1, "previous winner is active again");
    t.expect(id_of(StrategyStore(tmp.root).load("k").active) == 1, "state survives a new instance");
    t.expect(!store.promote("../escape", plan(1), 0), "keys cannot leave the cache directory");
}

DREX_TEST(store_survives_corruption, "core,strategy") {
    TempStore tmp("drex_store_corrupt_test");
    StrategyStore store(tmp.root);
    t.expect(store.promote("k", plan(1), 0) && store.promote("k", plan(2), 1), "seed");
    const auto file = tmp.root / "strategies" / "k.json";
    for (const char* bad : {"", "{\"schema\": 1, \"active\": {\"id\"", "[]", "{\"schema\": 999}"}) {
        { std::ofstream f(file, std::ios::trunc); f << bad; }
        const auto rec = store.load("k");
        t.expect(!rec.active && !rec.warning.empty(), "unreadable record is a reported miss, not a crash");
    }
    t.expect(static_cast<bool>(store.promote("k", plan(5), 0)), "a corrupt record can be replaced");
    t.expect(id_of(store.load("k").active) == 5, "recovered");
}

DREX_TEST(store_serializes_concurrent_writers, "core,strategy") {
    TempStore tmp("drex_store_concurrent_test");
    constexpr int kWriters = 4, kEach = 10;
    std::atomic<int> wins{0}, torn{0};
    std::vector<std::thread> threads;
    for (int w = 0; w < kWriters; ++w)
        threads.emplace_back([&, w] {
            StrategyStore store(tmp.root);
            for (int done = 0; done < kEach;) {
                const auto rec = store.load("k");
                if (!rec.warning.empty()) { ++torn; return; }
                if (store.promote("k", plan(w), rec.revision)) { ++wins; ++done; }
                if (!store.append_history("k", plan(w))) { ++torn; return; }
            }
        });
    for (auto& th : threads) th.join();
    t.expect(torn == 0, "readers never observe a partial file");
    t.expect(StrategyStore(tmp.root).load("k").revision == static_cast<std::uint64_t>(wins.load()) && wins == kWriters * kEach,
             "no update is lost");
    std::ifstream f(tmp.root / "history" / "k.jsonl");
    std::string line;
    std::size_t lines = 0;
    bool ok = true;
    while (std::getline(f, line)) { ++lines; ok = ok && static_cast<bool>(json::parse(line)); }
    t.expect(ok && lines >= static_cast<std::size_t>(kWriters * kEach), "history lines stay intact");
}

DREX_TEST(unfinished_trial_differs_from_one_never_started, "core,strategy") {
    std::vector<StrategyCandidate> cands(3);
    cands[1].plan.steal_subchunks = 1;
    cands[2].plan.steal_subchunks = 2;
    double clock = 0.0;
    const auto run = [&](std::size_t i, std::uint32_t) {
        TrialOutcome o;
        clock += i == 1 ? 8.0 : 1.0;
        o.out_of_time = i == 1;
        o.metrics = {10.0, 1.0, 1.0};
        o.correct = true;
        return o;
    };
    const auto r = validate_candidates(cands, false, 5.0, run, [&] { return clock; });
    t.expect(r.selected == 0 && r.state[0] == CandidateState::Measured, "the measured reference is used");
    t.expect(r.state[1] == CandidateState::NoTimeLeft && !r.error[1].empty(), "started but unfinished: says so");
    t.expect(r.state[2] == CandidateState::NoTimeLeft && r.error[2].empty(), "never started: no verdict");
}

DREX_TEST(monitor_reports_the_latest_window, "core,strategy") {
    RuntimePerformanceMonitor m;
    for (std::size_t i = 0; i + 1 < RuntimePerformanceMonitor::kDecodeWindow; ++i) m.on_decode(200, 4.0);
    t.expect(m.decode_ms() == 0.0 && m.decode_windows() == 0, "an unfinished window says nothing");
    m.on_decode(200, 4.0);
    t.expect(m.decode_ms() == 4.0 && m.decode_windows() == 1, "its median once it is complete");
    for (std::size_t i = 0; i < RuntimePerformanceMonitor::kRequestWindow; ++i) m.on_prefill(100, 50.0);
    t.expect(std::abs(m.prefill_ms_per_token() - 0.5) < 1e-6, "prefill per token");
    m.reset();
    t.expect(m.decode_ms() == 0.0 && !m.drifted(), "reset forgets it");
}

DREX_TEST(request_cost_depends_on_decode_length, "core,strategy") {
    const TrialMetrics fast_start{10, 5, 5}, fast_decode{40, 1, 1};
    t.expect(combined_gain(fast_start, fast_decode, 1) < 0, "short generation prefers first-token latency");
    t.expect(combined_gain(fast_start, fast_decode, 64) > 0, "long generation prefers decode throughput");
    t.expect(combined_gain(fast_start, fast_decode) < 0, "default non-text objective preserved");
}

DREX_TEST(mixed_attention_cost, "strategy") {
    drex::strategy::ModelWorkload w;
    w.layers = 2; w.heads = 4; w.head_dim = 8; w.kv_bytes_per_token = 256;
    w.attention_windows = {0, 2};
    t.expect(w.attention_flops(4, false) == 128 * (10 + 7), "causal plus sliding pairs");
    t.expect(w.attention_flops(4, true) == 128 * (4 + 2), "last row only");
    t.expect(w.kv_read_bytes(4) == 128 * 6, "per-layer KV traffic");
    const auto fp = workload_fingerprint(w);
    w.attention_windows = {2, 0};
    t.expect(fp != workload_fingerprint(w), "locality layout invalidates cached routes");
}

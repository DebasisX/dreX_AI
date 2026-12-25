// StrategyManager end to end on a mock model: one operator whose speed depends only on its kernel policy.
// The good kernel is twice as fast, so timing noise on a busy test machine cannot change the outcome.
#include "framework/drex_test.hpp"
#include "drex/tuner/strategy_manager.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>

using namespace drex;
using namespace drex::strategy;

namespace {

constexpr std::size_t kN = 2048, kK = 2048;

void spin_ms(double ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(ms);
    while (std::chrono::steady_clock::now() < end) {}
}

class MockModel final : public IModel {
public:
    bool invalid_default = false, short_error = false;
    Placement executing = Placement::CpuOnly;
    void set_strategy(const StrategyPlan* p) override {
        executing = short_error && p ? p->placement : Placement::CpuOnly;
    }
    Placement executed_placement() const noexcept override { return executing; }
    StrategyPlan resolve_plan(const RuntimePlanner&) override {
        StrategyPlan p;
        if (invalid_default || short_error) {
            p.placement = Placement::GpuResident;
            p.backend = "mock";
            p.gpu_layers = 4;
            p.lm_head_on_gpu = true;
        }
        return p;
    }
    bool wrong_when_tuned = false;
    bool screening_is_faster = false; // the screened LM head halves the decode time
    double step_ms = 1.0; // of a token with the slow kernel
    double operator_takes_ms = 0.0; // real time of a timed operator, whatever time it reports
    std::size_t best_token_threads = 0; // single tokens run twice as fast with exactly this setting (0 = no setting is faster)
    std::size_t best_prompt_threads = 1; // prompts run twice as fast with exactly this setting (0 = all cores)
    double prompt_ms = 1.0;
    std::size_t paged_forwards = 0;
    std::size_t forwards = 0;
    std::function<void()> on_forward;

    static bool fast(const RuntimePlanner& pl) {
        const auto& p = pl.policy_for(WeightFormat::F16, 1, kN, kK);
        return p.gemv_nr == 1 && p.gemv_k_unroll == 8 && p.gemv_prefetch_bytes == 0 && !p.direct_bf16_act;
    }

    const ModelConfig& config() const noexcept override { return cfg_; }
    Result<std::size_t> prefill(std::span<const std::size_t> tokens, const SamplingParams&, const RuntimePlanner& pl, ThreadPool&) override {
        kv_ = tokens.size();
        return next(tokens.back(), prompt_ms * prompt_factor(pl), pl);
    }
    Result<std::size_t> decode_next(std::size_t token, const SamplingParams&, const RuntimePlanner& pl, ThreadPool&) override {
        ++kv_;
        return next(token, step_ms * (fast(pl) ? 0.5 : 1.0) * head_factor(pl) * token_factor(pl), pl);
    }
    Result<aligned_vector<float>> forward_logits(std::span<const std::size_t> ids, const RuntimePlanner&, ThreadPool&) override {
        aligned_vector<float> v(1000);
        v[0] = 1.0f; v[1] = 2.0f; v[2] = 3.0f;
        if (short_error && executing == Placement::GpuResident && ids.size() == 32 && ids.front() == 32)
            v[2] = -3.0f;
        return v;
    }
    bool supports_paged_attention() const noexcept override { return true; }
    Result<std::vector<std::size_t>> forward_paged_batch(
        std::span<const std::size_t> tokens, std::span<const std::size_t> lens, std::span<const std::size_t>,
        std::span<const std::uint32_t>, std::size_t, PagedKVCache&, std::span<const SamplingParams>, std::span<ServedSequence* const>, const RuntimePlanner&, ThreadPool&) override {
        ++paged_forwards;
        spin_ms(0.2);
        std::vector<std::size_t> out;
        std::size_t at = 0;
        for (const std::size_t n : lens) { at += n; out.push_back((tokens[at - 1] * 31 + 7) % 1000); }
        return out;
    }
    void reset() noexcept override { kv_ = 0; }
    bool is_eos(std::size_t) const noexcept override { return false; }
    std::size_t kv_seq_len() const noexcept override { return kv_; }

    ModelWorkload describe_workload() const override {
        ModelWorkload w;
        w.architecture = "mock"; w.kv_dtype = "bf16";
        w.layers = 4; w.vocab = 1000; w.max_seq_len = 512; w.kv_bytes_per_token = 64;
        OperatorShape o;
        o.role = "ffn"; o.fmt = WeightFormat::F16; o.N = kN; o.K = kK; o.row_bytes = kK * 2; o.per_forward = 4;
        w.add(o);
        o.role = "lm_head"; o.K = kK / 2; o.row_bytes = kK; o.per_forward = 1; o.last_token_only = true;
        w.add(o);
        return w;
    }
    double time_operator(const OperatorShape&, std::size_t, std::size_t n, const RuntimePlanner& pl, ThreadPool&, std::size_t batch) override {
        for (const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(operator_takes_ms); std::chrono::steady_clock::now() < end;) {}
        if (batch > 1) return 1e-3 * prompt_factor(pl) * static_cast<double>(n);
        return (fast(pl) ? 0.5e-3 : 1e-3) * head_factor(pl) * token_factor(pl) * static_cast<double>(n); // simulated, costs no test time
    }
    HeadScreen* head_screen(ThreadPool& pool) override {
        if (!screen_) screen_ = HeadScreen::build(head_, pool);
        return screen_.get();
    }
    void release_head_screen() noexcept override { screen_.reset(); }
    bool has_screen() const { return screen_ != nullptr; }

private:
    Result<std::size_t> next(std::size_t token, double ms, const RuntimePlanner& pl) {
        ++forwards;
        if (on_forward) on_forward();
        spin_ms(short_error && executing == Placement::GpuResident ? ms * 0.1 : ms);
        return (token * 31 + 7 + (wrong_when_tuned && fast(pl) ? 1 : 0)) % 1000;
    }
    double prompt_factor(const RuntimePlanner& pl) const { return pl.prompt_threads() == best_prompt_threads ? 0.5 : 1.0; }
    double token_factor(const RuntimePlanner& pl) const { return best_token_threads > 0 && pl.token_threads() == best_token_threads ? 0.5 : 1.0; }
    double head_factor(const RuntimePlanner& pl) const { return screening_is_faster && pl.head_screen() ? 0.5 : 1.0; }
    ModelConfig cfg_{};
    std::size_t kv_ = 0;
    std::vector<std::uint16_t> file_ = std::vector<std::uint16_t>(64 * 64, 0x3C00);
    QuantLinearWeight head_{WeightFormat::F16, reinterpret_cast<const std::uint8_t*>(file_.data()), 64, 64};
    std::unique_ptr<HeadScreen> screen_;
};

// One "process start" per manager; the cache directory and the mock survive between them
struct Fixture {
    std::filesystem::path root;
    HardwareProfile       hw = HardwareProfile::probe_live();
    RuntimePlanner        planner{hw};
    ThreadPool            pool{hw};
    MockModel             model;

    explicit Fixture(const char* name) : root(std::filesystem::temp_directory_path() / name) {
        wipe();
        CpuDtypeKernelPolicy slow;
        slow.tuned = true;
        slow.gemv_nr = slow.gemv_nr_aliased = 2;
        slow.gemv_k_unroll = slow.gemv_k_unroll_aliased = 4;
        planner.set_policy(WeightFormat::F16, slow);
    }
    ~Fixture() { wipe(); }
    void wipe() const { std::error_code ec; std::filesystem::remove_all(root, ec); }

    StrategyManager manager(std::size_t server_batch = 0, std::size_t steps = 64) {
        TuneOptions o;
        o.server_batch = server_batch;
        o.expected_decode_steps = steps;
        o.cache_dir = root;
        return StrategyManager(model, planner, pool, nullptr, kCpuBit, o);
    }
    std::filesystem::path record(const StrategyManager& m) const { return root / "strategies" / (m.report().key + ".json"); }
    static std::string read(const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        return {std::istreambuf_iterator<char>(f), {}};
    }
};

} // namespace

DREX_TEST(cold_start_finds_stores_and_reuses_the_winner, "core,strategy") {
    Fixture f("drex_manager_cold");
    {
        auto m = f.manager();
        t.expect(static_cast<bool>(m.start(TuneMode::Auto)), "start");
        const auto* a = m.active();
        if (!t.expect(a != nullptr, "a strategy is active: " + m.report().note)) return;
        t.expect(a->plan.kernels.size() >= 1 && MockModel::fast(f.planner), "the fast kernel was discovered and installed");
        t.expect(a->status == Validation::Validated && a->pairs >= 5 && a->ci_low > 0.0, "with paired evidence");
        t.expect(m.report().seconds <= 10.0, "within the startup budget");
        t.expect(f.model.kv_seq_len() == 0, "no trial tokens are left in the KV cache");
    }
    f.model.forwards = 0;
    auto m = f.manager();
    f.planner.clear_shape_policies();
    t.expect(static_cast<bool>(m.start(TuneMode::Auto)), "second start");
    t.expect(m.report().from_cache && !m.report().measured && f.model.forwards == 0, "a cache hit measures nothing");
    t.expect(MockModel::fast(f.planner), "the stored kernel is installed");
}

// A machine with 6 fast and 4 slow cores: the slow ones only help when they are measured to help
DREX_TEST(prompt_threads_follow_the_measurement, "core,strategy,threads") {
    const auto hybrid = [](Fixture& f) {
        HardwareProfile hw = f.hw;
        hw.physical_cores = 10; hw.p_core_count = 6; hw.e_core_count = 4;
        hw.optimal_gemm_threads = hw.optimal_gemv_threads = 10;
        const CoreInfo first = hw.cores.empty() ? CoreInfo{} : hw.cores[0];
        hw.cores.assign(10, first); // all on one CPU: the mock's timings are simulated, only the count matters
        for (std::size_t i = 6; i < 10; ++i) hw.cores[i].kind = CoreKind::Efficiency;
        return hw;
    };
    {
        Fixture f("drex_manager_all_cores");
        RuntimePlanner planner(hybrid(f));
        ThreadPool pool(planner.hw());
        StrategyManager m(f.model, planner, pool, nullptr, kCpuBit, [&] { TuneOptions o; o.cache_dir = f.root; return o; }());
        (void)m.start(TuneMode::Auto);
        t.expect(m.active() && m.active()->plan.prompt_threads == 0 && planner.prompt_threads() == 0, "no gain: every core works on prompts");
        const auto& tried = m.report().kernels;
        t.expect(std::any_of(tried.begin(), tried.end(), [](const auto& k) { return k.role == "prompt_threads" && k.completed && k.candidates >= 5; }),
                 "but fewer were tried");
    }
    Fixture f("drex_manager_fast_cores");
    f.model.best_prompt_threads = 6;
    f.model.prompt_ms = 20.0;
    RuntimePlanner planner(hybrid(f));
    ThreadPool pool(planner.hw());
    TuneOptions o;
    o.cache_dir = f.root;
    o.expected_decode_steps = 4;
    {
        StrategyManager m(f.model, planner, pool, nullptr, kCpuBit, o);
        (void)m.start(TuneMode::Auto);
        t.expect(m.active() && m.active()->plan.prompt_threads == 6 && planner.prompt_threads() == 6, "the fast cores alone win: " + m.report().note);
    }
    t.expect(planner.plan_gemm(512, 2048, 2048).num_threads == 6 && planner.plan_elementwise(512, 2048).num_threads == 6 &&
             planner.plan_attention(4096, 512).num_threads == 6, "prompt work is planned for 6 threads");
    t.expect(planner.plan_gemv(65536, 2048).num_threads == 10, "single tokens keep their own choice");
    planner.set_prompt_threads(0);
    f.model.forwards = 0;
    StrategyManager m(f.model, planner, pool, nullptr, kCpuBit, o);
    (void)m.start(TuneMode::Auto);
    t.expect(f.model.forwards == 0 && planner.prompt_threads() == 6, "the next start reuses the choice without measuring");
    (void)m.start(TuneMode::Off);
    t.expect(planner.prompt_threads() == 0, "off uses every core");

    // The slow cores were only busy with another program: once they are free, the next start finds out
    f.model.best_prompt_threads = 0;
    (void)m.start(TuneMode::Auto);
    t.expect(m.report().measured && m.active() && m.active()->plan.prompt_threads == 0, "all cores win again: " + m.report().note);
    f.model.forwards = 0;
    (void)m.start(TuneMode::Auto);
    t.expect(f.model.forwards == 0 && planner.prompt_threads() == 0, "and that is stored");
}

// The memory is often saturated by a part of the fast cores
DREX_TEST(decode_threads_follow_the_measurement, "core,strategy,threads") {
    Fixture f("drex_manager_decode_threads");
    HardwareProfile hw = f.hw;
    hw.physical_cores = 10; hw.p_core_count = 6; hw.e_core_count = 4;
    hw.optimal_gemm_threads = hw.optimal_gemv_threads = 10;
    const CoreInfo first = hw.cores.empty() ? CoreInfo{} : hw.cores[0];
    hw.cores.assign(10, first);
    for (std::size_t i = 6; i < 10; ++i) hw.cores[i].kind = CoreKind::Efficiency;
    RuntimePlanner planner(hw);
    ThreadPool pool(hw);
    TuneOptions o;
    o.cache_dir = f.root;
    f.model.best_token_threads = 4;
    StrategyManager m(f.model, planner, pool, nullptr, kCpuBit, o);
    (void)m.start(TuneMode::Auto);
    t.expect(m.active() && m.active()->plan.token_threads == 4 && planner.token_threads() == 4, "a part of the fast cores wins: " + m.report().note);
    t.expect(planner.plan_gemv(65536, 2048).num_threads == 4 && planner.plan_linear_for_format(1, 65536, 2048, WeightFormat::GGUF_Q8_0, 2176).num_threads == 4 &&
             planner.plan_gemm(512, 2048, 2048).num_threads == 10, "only the linear layers of single tokens use fewer threads");
    f.model.forwards = 0;
    (void)m.start(TuneMode::Auto);
    t.expect(f.model.forwards == 0 && planner.token_threads() == 4, "the next start reuses the choice without measuring");
    (void)m.start(TuneMode::Off);
    t.expect(planner.token_threads() == 0, "off uses every core");
    f.model.best_token_threads = 0;
    (void)m.start(TuneMode::Auto);
    t.expect(m.active() && m.active()->plan.token_threads == 4, "nothing is clearly faster: the choice stays");
}

DREX_TEST(lm_head_is_screened_only_when_that_is_faster, "core,strategy") {
    {
        Fixture f("drex_manager_full_head");
        auto m = f.manager();
        (void)m.start(TuneMode::Auto);
        t.expect(m.active() && !m.active()->plan.screened_head && !f.model.has_screen(), "no gain: every row is evaluated, and nothing is kept");
    }
    Fixture f("drex_manager_screen");
    f.model.screening_is_faster = true;
    {
        auto m = f.manager();
        (void)m.start(TuneMode::Auto);
        t.expect(m.active() && m.active()->plan.screened_head && !m.active()->plan.kernels.empty(), "found together with the kernel");
        t.expect(f.planner.head_screen() && f.model.has_screen(), "and in use");
    }
    f.planner.set_head_screen(nullptr);
    f.model.release_head_screen();
    f.model.forwards = 0;
    auto m = f.manager();
    (void)m.start(TuneMode::Auto);
    t.expect(f.model.forwards == 0 && f.planner.head_screen() && f.model.has_screen(), "a cache hit builds it again and measures nothing");
    (void)m.start(TuneMode::Off);
    t.expect(!f.planner.head_screen(), "off evaluates every row");
}

// A slow model: the first start found a better plan but had no time to try it. The next one has time for a few pairs, too few to
// validate anything. The default was never validated either, so the plan that clearly leads is used from then on.
DREX_TEST(an_untried_plan_replaces_a_default_that_was_never_validated, "core,strategy") {
    Fixture f("drex_manager_untried");
    f.model.screening_is_faster = true;
    std::string key;
    {
        auto m = f.manager();
        (void)m.start(TuneMode::Auto);
        if (!t.expect(m.active() && m.active()->plan.screened_head, "found")) return;
        key = m.report().key;
        StrategyRecord r = *m.active();
        r.rival = r.plan;
        r.plan = StrategyPlan{};
        r.contested = r.rival_is_challenger = true;
        r.explored = false;
        r.status = Validation::Provisional;
        r.evidence.clear();
        r.starts = 1;
        const StrategyStore store(f.root);
        t.expect(static_cast<bool>(store.update(key, record_to_json(r), store.load(key).revision)), "stored as a start without time leaves it");
        std::error_code ec; // a start without time publishes no snapshot of its result either
        std::filesystem::remove(f.root / "strategies" / (m.prepared_key() + ".json"), ec);
    }
    f.model.step_ms = 10.0;
    TuneOptions o;
    o.cache_dir = f.root;
    o.expected_decode_steps = 64;
    o.startup_budget_s = 1.6; // about three pairs
    StrategyManager m(f.model, f.planner, f.pool, nullptr, kCpuBit, o);
    (void)m.start(TuneMode::Auto);
    if (m.report().decision.pairs < 2) { t.skip("this machine is too busy for two pairs"); return; }
    t.expect(m.active() && m.active()->plan.screened_head, std::to_string(m.report().decision.pairs) + " pairs: the plan that leads is used");
}

DREX_TEST(off_measures_and_stores_nothing, "core,strategy") {
    Fixture f("drex_manager_off");
    auto m = f.manager();
    t.expect(static_cast<bool>(m.start(TuneMode::Off)), "start");
    t.expect(m.active() == nullptr && f.model.forwards == 0 && !std::filesystem::exists(f.root), "untouched");
}

DREX_TEST(fast_but_wrong_kernel_is_refused, "core,strategy") {
    Fixture f("drex_manager_wrong");
    f.model.wrong_when_tuned = true;
    auto m = f.manager();
    t.expect(static_cast<bool>(m.start(TuneMode::Auto)), "start");
    t.expect(m.active() && m.active()->plan.kernels.empty() && !MockModel::fast(f.planner), "the default stays");
    bool reported = false;
    for (const auto& c : m.report().candidates) reported = reported || c.state == CandidateState::Incorrect;
    t.expect(reported, "the report says why");
}

DREX_TEST(decode_hints_do_not_share_cached_winners, "core,strategy") {
    Fixture f("drex_manager_horizon");
    auto short_run = f.manager(0, 1);
    auto long_run = f.manager(0, 128);
    (void)short_run.start(TuneMode::Off);
    (void)long_run.start(TuneMode::Off);
    t.expect(short_run.report().key != long_run.report().key, "workload horizons have distinct keys");
}

DREX_TEST(verify_changes_nothing, "core,strategy") {
    Fixture f("drex_manager_verify");
    auto m = f.manager();
    (void)m.start(TuneMode::Auto);
    const std::string before = Fixture::read(f.record(m));
    f.model.forwards = 0;
    t.expect(static_cast<bool>(m.start(TuneMode::Verify)), "verify");
    t.expect(f.model.forwards > 0 && m.report().measured, "trials ran");
    t.expect(!before.empty() && Fixture::read(f.record(m)) == before, "the stored record is byte-identical");
    t.expect(MockModel::fast(f.planner), "the winner is still in use");
}

DREX_TEST(drift_reopens_the_comparison_once, "core,strategy") {
    Fixture f("drex_manager_drift");
    {
        auto m = f.manager();
        (void)m.start(TuneMode::Auto);
        m.note_drift("test");
        t.expect(MockModel::fast(f.planner), "drift alone does not change the running plan");
    }
    {
        auto m = f.manager();
        (void)m.start(TuneMode::Auto);
        bool with_default = false;
        for (const auto& c : m.report().candidates) with_default = with_default || c.plan == StrategyPlan{};
        t.expect(m.report().measured && with_default, "the winner meets the default again");
        t.expect(m.active() && m.active()->plan.kernels.size() >= 1, "and keeps its place");
    }
    auto m = f.manager();
    (void)m.start(TuneMode::Auto);
    t.expect(m.report().from_cache && !m.report().measured, "settled: the next start is a cache hit");
}

DREX_TEST(damaged_cache_is_reported_and_rebuilt, "core,strategy") {
    Fixture f("drex_manager_damaged");
    std::filesystem::path path;
    {
        auto m = f.manager();
        (void)m.start(TuneMode::Auto);
        path = f.record(m);
    }
    { std::ofstream o(path, std::ios::binary | std::ios::trunc); o << "{\"schema\":1,\"act"; }
    auto m = f.manager();
    t.expect(static_cast<bool>(m.start(TuneMode::Auto)), "start succeeds");
    t.expect(!m.report().warnings.empty() && m.report().measured, "warned and tuned again");
    auto again = f.manager();
    (void)again.start(TuneMode::Auto);
    t.expect(again.report().from_cache && !again.report().measured, "the record is usable again");
}

DREX_TEST(cancelled_tuning_is_safe_and_resumes, "core,strategy") {
    Fixture f("drex_manager_cancel");
    {
        auto m = f.manager();
        f.model.on_forward = [&] { m.cancel(); };
        t.expect(static_cast<bool>(m.start(TuneMode::Deep)), "a cancelled run is not an error");
        f.model.on_forward = nullptr;
        t.expect(m.report().cancelled && !MockModel::fast(f.planner), "nothing unproven is in use");
    }
    auto m = f.manager();
    (void)m.start(TuneMode::Auto);
    t.expect(m.active() && m.active()->plan.kernels.size() >= 1, "the next start completes the search");
}

DREX_TEST(batched_serving_has_its_own_strategy, "core,strategy") {
    Fixture f("drex_manager_server");
    {
        auto m = f.manager(8);
        t.expect(static_cast<bool>(m.start(TuneMode::Auto)), "start");
        const auto* s = m.server_active();
        if (!t.expect(s != nullptr && m.active() != nullptr, "both workloads have a strategy: " + m.report().server_note)) return;
        t.expect(f.model.paged_forwards > 0 && s->plan.placement == Placement::CpuOnly && s->measured.valid(), "batches were measured");
        t.expect(m.report().server_key != m.report().key, "under a key of their own");
        t.expect(MockModel::fast(f.planner), "a batch of one still gets the tuned single-token kernel");
        t.expect(m.report().seconds <= 10.0, "both stages share one budget");
    }
    f.model.forwards = f.model.paged_forwards = 0;
    auto m = f.manager(8);
    (void)m.start(TuneMode::Auto);
    t.expect(m.server_active() && f.model.forwards == 0 && f.model.paged_forwards == 0, "the next start measures nothing");
    m.on_request(128);
    m.on_server_batch();
    t.expect(m.active() && MockModel::fast(f.planner), "switching between the two keeps the kernels");
}

DREX_TEST(auto_and_deep_share_offline_and_learn_unseen_shapes, "core,strategy") {
    Fixture f("drex_unified_snapshot");
    auto m = f.manager();
    auto& search = *f.model.kernel_search;
    f.model.on_forward = [&] { search.choices["decode"] = 1; };
    t.expect(bool(m.start(TuneMode::Auto)), "cold automatic search");
    f.model.on_forward = {};
    t.expect(search.allowed() && MockModel::fast(f.planner), "first-use tuning remains enabled");
    t.expect(bool(m.start(TuneMode::Offline)) && bool(m.select_request(128)), "automatic winner published");
    t.expect(!m.select_request(257) && !search.allowed() && search.lookup("decode") == 1, "strict coverage");
    t.expect(bool(m.start(TuneMode::Auto)) && m.report().from_cache && search.allowed(), "warm automatic startup");
    t.expect(bool(m.select_request(257)), "uncached prompt");
    search.choices["long"] = 4;
    ++search.trials;
    m.complete_prefill(257);
    const auto revision = StrategyStore(f.root).load(m.prepared_key()).revision;
    m.complete_prefill(257);
    t.expect(StrategyStore(f.root).load(m.prepared_key()).revision == revision, "no repeated publication");
    bool compared = false;
    f.model.on_forward = [&] {
        compared |= search.incumbent("decode") == 1;
        search.choices["decode"] = 2;
    };
    t.expect(bool(m.start(TuneMode::Deep)) && compared, "deep revisits previous kernel choices");
    f.model.on_forward = {};
    t.expect(StrategyStore(f.root).load(m.prepared_key()).revision > revision, "deep commits without length list");
    f.model.forwards = 0;
    auto replay = f.manager();
    t.expect(bool(replay.start(TuneMode::Offline)) && bool(replay.select_request(128)) &&
             bool(replay.select_request(257)) && !replay.select_request(258), "exact coverage survives retuning");
    t.expect(search.lookup("decode") == 2 && search.lookup("long") == 4, "new winner and untouched shapes");
    t.expect(f.model.forwards == 0 && !search.allowed() && MockModel::fast(f.planner), "no replay timing");
}

DREX_TEST(a_search_without_time_goes_on_at_the_next_start, "core,strategy") {
    Fixture f("drex_cut_search");
    const auto start = [&](double budget) {
        TuneOptions o;
        o.cache_dir = f.root;
        o.startup_budget_s = budget;
        StrategyManager m(f.model, f.planner, f.pool, nullptr, kCpuBit, o);
        (void)m.start(TuneMode::Auto);
        return std::pair{m.active() != nullptr, m.active() != nullptr && m.active()->explored};
    };
    f.model.operator_takes_ms = 12.0; // no search ends in time, but the default can be measured
    const auto [stored, explored] = start(1.0);
    t.expect(stored && !MockModel::fast(f.planner), "the default runs meanwhile");
    t.expect(!explored, "nothing found because the time ran out is not a result");
    f.model.operator_takes_ms = 0.0;
    (void)start(10.0);
    t.expect(MockModel::fast(f.planner), "the next start finds the fast kernels");
}

DREX_TEST(device_modes_share_the_kernels_of_a_gpu, "core,strategy") {
    Fixture f("drex_shared_gpu_kernels");
    auto& search = *f.model.kernel_search;
    TuneOptions o;
    o.cache_dir = f.root;
    const auto start = [&](std::uint8_t mask) {
        StrategyManager m(f.model, f.planner, f.pool, nullptr, mask, o);
        (void)m.start(TuneMode::Auto);
        return search.lookup("cuda.shape");
    };
    f.model.on_forward = [&] { search.choices.try_emplace("cuda.shape", 5); };
    t.expect(start(kCpuBit | kGpuBit) == 5, "found by measuring");
    f.model.on_forward = [&] { search.choices.try_emplace("cuda.shape", 9); };
    t.expect(start(kCpuBit | kGpuBit | kNpuBit) == 5, "one more device: the same kernel, not a new search");
    t.expect(start(kCpuBit) != 5, "a mode without the GPU has no use for it");
}

DREX_TEST(stale_auto_cannot_replace_a_newer_snapshot, "core,strategy") {
    Fixture f("drex_stale_writer");
    auto stale = f.manager();
    t.expect(bool(stale.start(TuneMode::Auto)), "initial generation");
    t.expect(bool(stale.select_request(301)), "new length selected");
    StrategyStore store(f.root);
    const auto key = stale.prepared_key();
    const auto before = store.load(key);
    if (!t.expect(before.active.has_value(), "automatic snapshot exists")) return;
    t.expect(bool(store.promote(key, *before.active, before.revision)), "another writer committed");
    stale.complete_prefill(301);
    t.expect(!stale.report().warnings.empty(), "revision conflict reported");
    auto replay = f.manager();
    t.expect(bool(replay.start(TuneMode::Offline)) && bool(replay.select_request(128)) &&
             !replay.select_request(301), "stale writer did not change coverage");
    t.expect(store.load(key).revision == before.revision + 1, "reader and stale writer leave generation intact");
}

DREX_TEST(incomplete_deep_keeps_committed_snapshot, "core,strategy") {
    Fixture f("drex_preserve_snapshot");
    auto m = f.manager();
    auto& search = *f.model.kernel_search;
    f.model.on_forward = [&] { search.choices["decode"] = 1; };
    t.expect(bool(m.start(TuneMode::Auto)), "establish incumbent");
    auto store = StrategyStore(f.root);
    const auto revision = store.load(m.prepared_key()).revision;
    f.model.on_forward = [&] { search.choices["decode"] = 9; m.cancel(); };
    (void)m.start(TuneMode::Deep);
    t.expect(m.report().cancelled && search.lookup("decode") == 1, "cancel restores the in-memory incumbent");
    TuneOptions opts;
    opts.cache_dir = f.root;
    opts.prepare_lengths = {17, 512};
    StrategyManager invalid(f.model, f.planner, f.pool, nullptr, kCpuBit, opts);
    f.model.on_forward = [&] { search.choices["decode"] = 7; };
    t.expect(!invalid.start(TuneMode::Deep), "partial preparation fails");
    t.expect(store.load(m.prepared_key()).revision == revision, "no partial commit");
    t.expect(bool(m.start(TuneMode::Offline)) && !m.select_request(17) && bool(m.select_request(128)) &&
             search.lookup("decode") == 1, "old snapshot still works");
}

DREX_TEST(offline_requires_preparation_and_runs_no_search, "core,strategy") {
    Fixture f("drex_offline");
    t.expect(parse_tune_mode("offline") == TuneMode::Offline, "offline parser");
    t.expect(!f.manager().start(TuneMode::Offline), "requires prepared routes");
    TuneOptions opts;
    opts.cache_dir = f.root;
    opts.prepare_lengths = {16, 128};
    StrategyManager prep(f.model, f.planner, f.pool, nullptr, kCpuBit, opts);
    t.expect(bool(prep.start(TuneMode::Deep)), "prepare");
    f.model.forwards = 0;
    auto offline = f.manager();
    t.expect(bool(offline.start(TuneMode::Offline)), "reopen snapshot");
    t.expect(bool(offline.select_request(16)) && bool(offline.select_request(128)), "covered");
    t.expect(!offline.select_request(17) && !offline.select_request(128, 1000), "reject missing coverage");
    t.expect(f.model.forwards == 0 && !offline.report().measured, "zero timing trials");
    offline.load_only(kCpuBit | kGpuBit);
    t.expect(!offline.select_request(128), "no cross-mask reuse");
}

DREX_TEST(cached_backend_choices_and_trusted_examples, "core,strategy") {
    Fixture f("drex_manager_oracle");
    TuneOptions opts;
    opts.cache_dir = f.root;
    opts.validation_tokens = {1, 2};
    opts.validation_logits.resize(1000);
    opts.validation_logits[0] = 1; opts.validation_logits[1] = 2; opts.validation_logits[2] = 3;
    const auto make = [&] {
        return StrategyManager(f.model, f.planner, f.pool, nullptr, kCpuBit, opts);
    };
    f.model.on_forward = [&] { f.model.kernel_search->choices["mock"] = 3; };
    auto first = make();
    t.expect(bool(first.start(TuneMode::Deep)), "matching trusted example");
    f.model.on_forward = {};
    auto reuse = make();
    t.expect(bool(reuse.start(TuneMode::Auto)) && reuse.report().from_cache, "ready on startup");
    t.expect(f.model.kernel_search->lookup("mock") == 3, "recovers kernel choices without explicit preparation");
    opts.validation_logits[2] = -3;
    auto reject = make();
    t.expect(!reject.start(TuneMode::Deep) && !reject.active(), "reject a wrong trusted example");
    t.expect(first.report().key != reject.report().key, "trusted data isolates strategies");
    opts.validation_tokens[0] = 1000;
    t.expect(!make().start(TuneMode::Auto), "invalid prompt rejected before inference");
}

DREX_TEST(rejected_default_cannot_displace_survivor, "core,strategy") {
    Fixture f("drex_manager_rejected_default");
    f.model.invalid_default = true; // asks for GPU but actually executes on CPU
    auto m = f.manager();
    t.expect(bool(m.start(TuneMode::Deep)), "search recovers");
    t.expect(m.active() && m.active()->status == Validation::Validated &&
             m.active()->plan.placement == Placement::CpuOnly, "surviving CPU plan validated");
    std::size_t attempts = 0;
    for (const auto& row : m.report().candidates)
        if (row.plan.placement == Placement::GpuResident) ++attempts;
    t.expect(attempts == 1, "failed default is not retried");
}

DREX_TEST(short_numerical_fallback_does_not_leak, "core,strategy") {
    Fixture f("drex_manager_specific_length");
    f.model.short_error = true;
    TuneOptions opts;
    opts.cache_dir = f.root;
    opts.prepare_lengths = {1, 32, 128};
    for (auto mode : {TuneMode::Deep, TuneMode::Auto, TuneMode::Offline}) {
        StrategyManager m(f.model, f.planner, f.pool, nullptr, kCpuBit | kGpuBit, opts);
        t.expect(bool(m.start(mode)), "open");
        for (const auto n : {128u, 32u, 1u, 32u, 128u}) {
            t.expect(bool(m.select_request(n)), "covered");
            const auto expected = n == 32 ? Placement::CpuOnly : Placement::GpuResident;
            t.expect(f.model.executed_placement() == expected, "only the failing length uses CPU");
        }
    }
}

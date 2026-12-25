#pragma once

#include "drex/profiler/hw_profile.hpp"
#include "drex/tuner/promotion.hpp"
#include "drex/common/status.hpp"
#include "drex/common/weight_format.hpp"
#include "drex/common/json_lite.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace drex::strategy {

// Bump when kernels or plan semantics change: stored winners then need revalidation
inline constexpr std::int64_t kKernelRevision = 19;

enum class Placement : std::uint8_t {
    CpuOnly, GpuResident, NpuResident, GpuPrefillCpuDecode, Tiered,
    PerOperator, // nothing resident: each linear operator is split across the allowed devices
};
enum class Validation : std::uint8_t {
    Provisional, // fastest correct candidate seen so far, without full promotion evidence
    Validated,   // passed every promotion rule, or is the confirmed reference
};

inline constexpr std::array<std::pair<Placement, std::string_view>, 6> kPlacementNames{{
    {Placement::PerOperator, "per_operator"},
    {Placement::CpuOnly, "cpu"},
    {Placement::GpuResident, "gpu_resident"},
    {Placement::NpuResident, "npu_resident"},
    {Placement::GpuPrefillCpuDecode, "gpu_prefill_cpu_decode"},
    {Placement::Tiered, "tiered"},
}};

inline std::string_view placement_name(Placement p) noexcept {
    for (const auto& [v, n] : kPlacementNames) if (v == p) return n;
    return "unknown";
}

// Kernel policy for one exact operator shape (see RuntimePlanner::set_shape_policy)
struct ShapeKernel {
    WeightFormat fmt = WeightFormat::Empty;
    std::size_t  N = 0, K = 0;
    bool         single_token = true;
    CpuDtypeKernelPolicy policy;
    bool operator==(const ShapeKernel&) const = default;
};

// Everything needed to execute a strategy. Resolved once, then immutable while it is in use.
struct StrategyPlan {
    Placement   placement           = Placement::CpuOnly;
    std::string backend;                     // accelerator API, e.g. "vulkan" (empty for CPU only)
    std::uint32_t device_index      = 0;
    std::size_t gpu_layers          = 0;     // 0 = as many as the placement implies
    std::size_t gpu_prefill_min_seq = 1;     // fixed phase boundary; online calibration must not move it
    bool        lm_head_on_gpu      = false;
    bool        shared_decode       = false; // CPU decode may still hand single operators to the accelerator
    std::size_t steal_subchunks     = 0;     // 0 = profile value
    std::size_t prompt_threads      = 0;     // threads for prompts and other work limited by arithmetic; 0 = all cores
    std::size_t token_threads       = 0;     // threads for the linear layers of single tokens, limited by memory; 0 = all cores
    bool        screened_head       = false; // greedy CPU decoding rules out most LM-head rows first (HeadScreen)
    std::vector<ShapeKernel> kernels;

    bool uses_accelerator() const noexcept { return placement != Placement::CpuOnly; }
    bool operator==(const StrategyPlan&) const = default;
};

// True when both plans run the prompt layers through the same program. They then differ only in
// single-token CPU work, so a difference in measured prefill time is noise.
inline bool same_prefill(const StrategyPlan& a, const StrategyPlan& b) noexcept {
    const auto single = [](const StrategyPlan& p) {
        for (const ShapeKernel& k : p.kernels) if (!k.single_token) return false;
        return true;
    };
    // The dispatch granularity and the thread count also affect a prompt that runs on the CPU
    const bool known = a.placement == Placement::GpuPrefillCpuDecode ||
                       (a.placement == Placement::CpuOnly && a.steal_subchunks == b.steal_subchunks && a.prompt_threads == b.prompt_threads);
    return known && b.placement == a.placement && a.backend == b.backend &&
           a.device_index == b.device_index && a.gpu_layers == b.gpu_layers && a.gpu_prefill_min_seq == b.gpu_prefill_min_seq &&
           a.lm_head_on_gpu == b.lm_head_on_gpu && a.shared_decode == b.shared_decode && single(a) && single(b);
}

// True when both plans keep the same weights on the same accelerator, so switching uploads nothing
inline bool same_residency(const StrategyPlan& a, const StrategyPlan& b) noexcept {
    return a.placement == b.placement && a.backend == b.backend && a.device_index == b.device_index &&
           a.gpu_layers == b.gpu_layers && a.lm_head_on_gpu == b.lm_head_on_gpu;
}

struct StrategyRecord {
    StrategyPlan plan;
    Validation   status = Validation::Provisional;
    std::string  hardware_fp, model_fp;
    std::string  weight_dtype, kv_dtype;
    std::uint8_t device_mask     = 0;
    std::int64_t kernel_revision = kKernelRevision;
    TrialMetrics measured;                   // medians of the validating trials
    double       gain    = 0.0;              // against the incumbent it replaced
    double       ci_low  = 0.0;
    std::size_t  pairs   = 0;
    std::size_t  windows = 0;
    std::string  created_utc;
    // Exploration continues over several starts, because one startup budget rarely covers everything
    bool         explored = false;           // every candidate was judged: later starts measure nothing
    std::size_t  starts   = 0;               // starts that spent time on it
    std::vector<std::string> screened;       // candidates already ruled out
    bool         contested = false;          // `plan` and `rival` are still being compared
    bool         rival_is_challenger = false; // else `rival` is the reference and `plan` challenges it
    StrategyPlan rival;
    std::vector<PairedTrial> evidence;       // pairs of the contested comparison so far
    // Exact length used for placement trials. Other lengths can reuse the
    // plan without becoming independent placement measurements.
    std::size_t measured_prompt = 0;
};

// Why a stored record cannot be used as is (empty = usable). Precision and device mask are explicit
// user constraints, so a record made under others is never applied, only reconsidered as a candidate.
inline std::string stale_reason(const StrategyRecord& r, std::string_view hardware_fp, std::string_view model_fp,
                                std::string_view weight_dtype, std::string_view kv_dtype, std::uint8_t device_mask) {
    if (r.kernel_revision != kKernelRevision) return "kernel revision changed";
    if (r.hardware_fp != hardware_fp)         return "hardware or driver changed";
    if (r.model_fp != model_fp)               return "model changed";
    if (r.weight_dtype != weight_dtype)       return "weight precision differs";
    if (r.kv_dtype != kv_dtype)               return "KV precision differs";
    if (r.device_mask != device_mask)         return "device mask differs";
    return {};
}

// ----------------------------------------------------------------------------
// JSON. Reading is strict: a missing or out-of-range field rejects the whole record.
// ----------------------------------------------------------------------------
namespace detail {

inline json::Value num(std::size_t v) { return json::Value(static_cast<std::int64_t>(v)); }
inline json::Value str(std::string_view s) { return json::Value(std::string(s)); }

// Collects the first error; every getter returns a harmless value after a failure
class Reader {
public:
    explicit Reader(const json::Value& v) : v_(v) { if (!v.is_object()) fail_at("object"); }
    std::size_t size(std::string_view key, std::size_t max) {
        const auto* x = v_.get(key);
        if (!x || !x->is_int() || x->as_int() < 0 || static_cast<std::uint64_t>(x->as_int()) > max) { fail_at(key); return 0; }
        return static_cast<std::size_t>(x->as_int());
    }
    double real(std::string_view key) {
        const auto* x = v_.get(key);
        if (!x || !x->is_number()) { fail_at(key); return 0.0; }
        return x->as_double();
    }
    bool flag(std::string_view key) {
        const auto* x = v_.get(key);
        if (!x || !x->is_bool()) { fail_at(key); return false; }
        return x->as_bool();
    }
    std::string text(std::string_view key) {
        const auto* x = v_.get(key);
        if (!x || !x->is_string()) { fail_at(key); return {}; }
        return x->as_string();
    }
    const json::Value* child(std::string_view key) {
        const auto* x = v_.get(key);
        if (!x) fail_at(key);
        return x;
    }
    void fail_at(std::string_view key) { if (error_.empty()) error_ = "missing or invalid '" + std::string(key) + "'"; }
    const std::string& error() const noexcept { return error_; }

private:
    const json::Value& v_;
    std::string error_;
};

} // namespace detail

inline json::Value policy_to_json(const CpuDtypeKernelPolicy& p) {
    using detail::num;
    json::Object o;
    o["tuned"]                       = json::Value(p.tuned);
    o["gemv_nr"]                     = num(p.gemv_nr);
    o["gemv_nr_aliased"]             = num(p.gemv_nr_aliased);
    o["gemv_k_unroll"]               = num(p.gemv_k_unroll);
    o["gemv_k_unroll_aliased"]       = num(p.gemv_k_unroll_aliased);
    o["gemv_prefetch_bytes"]         = num(p.gemv_prefetch_bytes);
    o["gemv_prefetch_bytes_aliased"] = num(p.gemv_prefetch_bytes_aliased);
    o["gemv_prefetch_hint"]          = detail::str(prefetch_hint_name(p.gemv_prefetch_hint));
    o["gemv_prefetch_hint_aliased"]  = detail::str(prefetch_hint_name(p.gemv_prefetch_hint_aliased));
    o["gemv_threads"]                = num(p.gemv_threads);
    o["gemm_mr"]                     = num(p.gemm_mr);
    o["gemm_nr"]                     = num(p.gemm_nr);
    o["gemm_mc"]                     = num(p.gemm_mc);
    o["gemm_kb_blocks"]              = num(p.gemm_kb_blocks);
    o["vnni_pack_min_m"]             = num(p.vnni_pack_min_m);
    o["swiglu_contiguous"]           = json::Value(p.swiglu_contiguous);
    o["direct_bf16_act"]             = json::Value(p.direct_bf16_act);
    return json::Value(std::move(o));
}

inline Result<CpuDtypeKernelPolicy> policy_from_json(const json::Value& v) {
    detail::Reader r(v);
    const auto hint = [&](std::string_view key) {
        const std::string s = r.text(key);
        if (s != "none" && s != "t0" && s != "nta") r.fail_at(key);
        return parse_prefetch_hint(s);
    };
    const auto at_least_one = [&](std::string_view key, std::size_t max) {
        const std::size_t x = r.size(key, max);
        if (x == 0) r.fail_at(key);
        return x;
    };
    constexpr std::size_t kMany = std::size_t{1} << 30;
    CpuDtypeKernelPolicy p;
    p.tuned                       = r.flag("tuned"); // untuned generic formats keep the compiled blocking
    p.gemv_nr                     = at_least_one("gemv_nr", 16);
    p.gemv_nr_aliased             = at_least_one("gemv_nr_aliased", 16);
    p.gemv_k_unroll               = at_least_one("gemv_k_unroll", 16);
    p.gemv_k_unroll_aliased       = r.size("gemv_k_unroll_aliased", 16);
    p.gemv_prefetch_bytes         = r.size("gemv_prefetch_bytes", 65536);
    p.gemv_prefetch_bytes_aliased = r.size("gemv_prefetch_bytes_aliased", 65536);
    p.gemv_prefetch_hint          = hint("gemv_prefetch_hint");
    p.gemv_prefetch_hint_aliased  = hint("gemv_prefetch_hint_aliased");
    p.gemv_threads                = r.size("gemv_threads", 4096);
    p.gemm_mr                     = at_least_one("gemm_mr", 16);
    p.gemm_nr                     = at_least_one("gemm_nr", 16);
    p.gemm_mc                     = r.size("gemm_mc", kMany);
    p.gemm_kb_blocks              = r.size("gemm_kb_blocks", kMany);
    p.vnni_pack_min_m             = r.size("vnni_pack_min_m", kMany);
    p.swiglu_contiguous           = r.flag("swiglu_contiguous");
    p.direct_bf16_act             = r.flag("direct_bf16_act");
    if (!r.error().empty()) return fail(ErrorCode::ParseError, "kernel policy: " + r.error());
    return p;
}

inline json::Value plan_to_json(const StrategyPlan& p) {
    using detail::num;
    json::Array kernels;
    for (const ShapeKernel& k : p.kernels) {
        json::Object o;
        o["format"]       = num(static_cast<std::size_t>(k.fmt));
        o["n"]            = num(k.N);
        o["k"]            = num(k.K);
        o["single_token"] = json::Value(k.single_token);
        o["policy"]       = policy_to_json(k.policy);
        kernels.emplace_back(std::move(o));
    }
    json::Object o;
    o["placement"]           = detail::str(placement_name(p.placement));
    o["backend"]             = detail::str(p.backend);
    o["device_index"]        = num(p.device_index);
    o["gpu_layers"]          = num(p.gpu_layers);
    o["gpu_prefill_min_seq"] = num(p.gpu_prefill_min_seq);
    o["lm_head_on_gpu"]      = json::Value(p.lm_head_on_gpu);
    o["shared_decode"]       = json::Value(p.shared_decode);
    o["steal_subchunks"]     = num(p.steal_subchunks);
    o["prompt_threads"]      = num(p.prompt_threads);
    o["token_threads"]       = num(p.token_threads);
    o["screened_head"]       = json::Value(p.screened_head);
    o["kernels"]             = json::Value(std::move(kernels));
    return json::Value(std::move(o));
}

inline Result<StrategyPlan> plan_from_json(const json::Value& v) {
    constexpr std::size_t kMany = std::size_t{1} << 30;
    detail::Reader r(v);
    StrategyPlan p;
    const std::string place = r.text("placement");
    bool known = false;
    for (const auto& [value, name] : kPlacementNames)
        if (name == place) { p.placement = value; known = true; }
    if (!known) r.fail_at("placement");
    p.backend             = r.text("backend");
    p.device_index        = static_cast<std::uint32_t>(r.size("device_index", 1024));
    p.gpu_layers          = r.size("gpu_layers", 1u << 16);
    p.gpu_prefill_min_seq = r.size("gpu_prefill_min_seq", kMany);
    p.lm_head_on_gpu      = r.flag("lm_head_on_gpu");
    p.shared_decode       = r.flag("shared_decode");
    p.steal_subchunks     = r.size("steal_subchunks", 16);
    p.prompt_threads      = r.size("prompt_threads", 4096);
    p.token_threads       = r.size("token_threads", 4096);
    p.screened_head       = r.flag("screened_head");
    if (p.uses_accelerator() == p.backend.empty()) r.fail_at("backend");
    const auto* kernels = r.child("kernels");
    if (kernels && !kernels->is_array()) { r.fail_at("kernels"); kernels = nullptr; }
    if (!r.error().empty()) return fail(ErrorCode::ParseError, "strategy plan: " + r.error());
    for (const json::Value& e : kernels->as_array()) {
        detail::Reader kr(e);
        ShapeKernel k;
        k.fmt          = static_cast<WeightFormat>(kr.size("format", kNumWeightFormats - 1));
        k.N            = kr.size("n", kMany);
        k.K            = kr.size("k", kMany);
        k.single_token = kr.flag("single_token");
        const auto* pol = kr.child("policy");
        if (k.fmt == WeightFormat::Empty) kr.fail_at("format");
        if (k.N == 0) kr.fail_at("n");
        if (k.K == 0) kr.fail_at("k");
        if (!kr.error().empty()) return fail(ErrorCode::ParseError, "strategy kernel: " + kr.error());
        auto policy = policy_from_json(*pol);
        if (!policy) return std::unexpected(policy.error());
        k.policy = *policy;
        p.kernels.push_back(std::move(k));
    }
    return p;
}

inline json::Value metrics_to_json(const TrialMetrics& t) {
    json::Object m;
    m["first_ms"]    = json::Value(t.first_ms);
    m["step_ms"]     = json::Value(t.step_ms);
    m["step_p95_ms"] = json::Value(t.step_p95_ms);
    return json::Value(std::move(m));
}

inline Result<TrialMetrics> metrics_from_json(const json::Value& v) {
    detail::Reader r(v);
    const TrialMetrics m{r.real("first_ms"), r.real("step_ms"), r.real("step_p95_ms")};
    if (!r.error().empty()) return fail(ErrorCode::ParseError, "strategy measurements: " + r.error());
    if (!m.valid()) return fail(ErrorCode::ParseError, "strategy measurements are not positive times");
    return m;
}

inline json::Value record_to_json(const StrategyRecord& s) {
    using detail::num;
    using detail::str;
    json::Array evidence;
    for (const PairedTrial& p : s.evidence) {
        json::Object e;
        e["window"]           = num(p.window);
        e["challenger_first"] = json::Value(p.challenger_first);
        e["incumbent"]        = metrics_to_json(p.incumbent);
        e["challenger"]       = metrics_to_json(p.challenger);
        evidence.emplace_back(std::move(e));
    }
    json::Array screened;
    for (const std::string& k : s.screened) screened.emplace_back(k);
    json::Object o;
    if (s.measured_prompt) o["measured_prompt"] = num(s.measured_prompt);
    o["explored"]        = json::Value(s.explored);
    o["starts"]          = num(s.starts);
    o["screened"]        = json::Value(std::move(screened));
    o["contested"]       = json::Value(s.contested);
    o["rival_is_challenger"] = json::Value(s.rival_is_challenger);
    o["rival"]           = plan_to_json(s.rival);
    o["evidence"]        = json::Value(std::move(evidence));
    o["plan"]            = plan_to_json(s.plan);
    o["status"]          = str(s.status == Validation::Validated ? "validated" : "provisional");
    o["hardware_fp"]     = str(s.hardware_fp);
    o["model_fp"]        = str(s.model_fp);
    o["weight_dtype"]    = str(s.weight_dtype);
    o["kv_dtype"]        = str(s.kv_dtype);
    o["device_mask"]     = num(s.device_mask);
    o["kernel_revision"] = json::Value(s.kernel_revision);
    o["measured"]        = metrics_to_json(s.measured);
    o["gain"]            = json::Value(s.gain);
    o["ci_low"]          = json::Value(s.ci_low);
    o["pairs"]           = num(s.pairs);
    o["windows"]         = num(s.windows);
    o["created_utc"]     = str(s.created_utc);
    return json::Value(std::move(o));
}

inline Result<StrategyRecord> record_from_json(const json::Value& v) {
    detail::Reader r(v);
    StrategyRecord s;
    const std::string status = r.text("status");
    if (status == "validated") s.status = Validation::Validated;
    else if (status != "provisional") r.fail_at("status");
    s.hardware_fp     = r.text("hardware_fp");
    s.model_fp        = r.text("model_fp");
    s.weight_dtype    = r.text("weight_dtype");
    s.kv_dtype        = r.text("kv_dtype");
    s.device_mask     = static_cast<std::uint8_t>(r.size("device_mask", 255));
    s.kernel_revision = static_cast<std::int64_t>(r.size("kernel_revision", std::size_t{1} << 30));
    s.gain            = r.real("gain");
    s.ci_low          = r.real("ci_low");
    s.pairs           = r.size("pairs", std::size_t{1} << 30);
    s.windows         = r.size("windows", std::size_t{1} << 30);
    s.created_utc     = r.text("created_utc");
    const auto* measured = r.child("measured");
    const auto* plan     = r.child("plan");
    const auto* rival    = r.child("rival");
    const auto* evidence = r.child("evidence");
    const auto* screened = r.child("screened");
    if (v.get("measured_prompt")) s.measured_prompt = r.size("measured_prompt", std::size_t{1} << 30);
    s.explored            = r.flag("explored");
    s.starts              = r.size("starts", std::size_t{1} << 30);
    s.contested           = r.flag("contested");
    s.rival_is_challenger = r.flag("rival_is_challenger");
    if (evidence && !evidence->is_array()) r.fail_at("evidence");
    if (screened && !screened->is_array()) r.fail_at("screened");
    if (!r.error().empty()) return fail(ErrorCode::ParseError, "strategy record: " + r.error());
    for (const json::Value& k : screened->as_array()) {
        if (!k.is_string()) return fail(ErrorCode::ParseError, "strategy record: missing or invalid 'screened'");
        s.screened.push_back(k.as_string());
    }
    auto m = metrics_from_json(*measured);
    if (!m) return std::unexpected(m.error());
    s.measured = *m;
    auto p = plan_from_json(*plan);
    if (!p) return std::unexpected(p.error());
    s.plan = std::move(*p);
    auto q = plan_from_json(*rival);
    if (!q) return std::unexpected(q.error());
    s.rival = std::move(*q);
    for (const json::Value& e : evidence->as_array()) {
        detail::Reader er(e);
        PairedTrial t;
        t.window           = static_cast<std::uint32_t>(er.size("window", 1u << 30));
        t.challenger_first = er.flag("challenger_first");
        const auto* inc = er.child("incumbent");
        const auto* cha = er.child("challenger");
        if (!er.error().empty()) return fail(ErrorCode::ParseError, "strategy evidence: " + er.error());
        auto i = metrics_from_json(*inc);
        auto c = metrics_from_json(*cha);
        if (!i) return std::unexpected(i.error());
        if (!c) return std::unexpected(c.error());
        t.incumbent  = *i;
        t.challenger = *c;
        s.evidence.push_back(t);
    }
    return s;
}

} // namespace drex::strategy

// drex_kbench: how close is each CPU kernel to what the core can physically do?
//
// Measures the instruction and memory ceilings (drex/profiler/probes), then runs the engine's own operators
// and reports each one as a percentage of the fastest time those ceilings allow.
#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/planner/planner.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/profiler/probes/cpu_peak.hpp"
#include "drex/tuner/autotuner_stages.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace drex;

namespace {

struct Args {
    std::vector<std::string> dtypes{"f32", "bf16", "bf16_vnni2", "f16", "q8_0", "q8_vnni4", "q4_0", "q4_vnni4", "q4_k", "q5_k", "q6_k"};
    std::vector<std::size_t> batch{1, 8, 64, 256};
    std::size_t rows = 1024, cols = 1024, threads = 0;
    std::vector<std::size_t> context{512, 2048};
    std::size_t head_dim = 64, heads = 16, kv_heads = 4;
    double sample_ms = 8.0;
    int samples = 5;
    bool linear = true, attention = true, threads_sweep = true;
    std::string json, isa;
};

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');) if (!t.empty()) out.push_back(t);
    return out;
}
std::vector<std::size_t> split_n(const std::string& s) {
    std::vector<std::size_t> out;
    for (const auto& t : split(s)) out.push_back(std::strtoull(t.c_str(), nullptr, 10));
    return out;
}

void usage() {
    std::puts("drex_kbench [--dtypes a,b] [--batch 1,16,64] [--rows N] [--cols K] [--threads T]\n"
              "            [--context 512,2048] [--head-dim D] [--heads H] [--kv-heads G]\n"
              "            [--only peaks|linear|attention|threads] [--isa avx2|avx_vnni|avx512] [--samples N] [--json out.json]\n"
              "--isa measures as if the CPU had nothing newer; combine it with a build for that DREX_ISA.\n"
              "Reports every CPU operator as a percentage of the measured instruction and memory ceilings.");
}

struct Timing { double seconds = 0.0, spread = 0.0; };

// Times several variants of the same work in alternating rounds: a machine that speeds up or slows down
// (shared host, temperature) then affects all of them alike.
std::vector<Timing> measure(const std::vector<std::function<void()>>& variants, const Args& a) {
    using Clock = std::chrono::steady_clock;
    const auto sec = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    std::vector<int> inner;
    for (const auto& fn : variants) {
        fn();
        const auto t = Clock::now();
        fn();
        inner.push_back(static_cast<int>(std::clamp(a.sample_ms * 1e-3 / std::max(1e-9, sec(t)), 1.0, 1e6)));
    }
    std::vector<std::vector<double>> rates(variants.size());
    for (int i = 0; i < a.samples; ++i)
        for (std::size_t v = 0; v < variants.size(); ++v) {
            variants[v](); // caches and tile configuration of this variant
            const auto t = Clock::now();
            for (int k = 0; k < inner[v]; ++k) variants[v]();
            rates[v].push_back(inner[v] / sec(t));
        }
    std::vector<Timing> out;
    for (auto& r : rates) {
        const Measurement m = Measurement::of(r);
        out.push_back({m.median > 0.0 ? 1.0 / m.median : 0.0, m.dispersion});
    }
    return out;
}

// The operand type decides which instructions can be used without changing the result's precision
double compute_ceiling(const std::vector<probes::ComputePeak>& p, const std::string& dtype, bool all) {
    const auto best = [&](const char* d) { return probes::best_compute_peak(p, d, all); };
    if (dtype == "f32") return best("f32");
    if (dtype.starts_with("bf16")) return std::max(best("f32"), best("bf16"));
    if (dtype == "f16") return best("f32"); // half-precision accumulation (avx512_fp16) is less accurate
    return std::max(best("f32"), best("int8"));
}

double memory_ceiling(const std::vector<probes::MemoryPeak>& p, const HardwareProfile& hw, double bytes, std::size_t threads) {
    const double per = bytes / static_cast<double>(threads);
    const char* level = per <= static_cast<double>(hw.l1d_bytes) ? "l1" : per <= static_cast<double>(hw.l2_bytes) ? "l2"
                      : bytes <= static_cast<double>(hw.l3_bytes) / 2 ? "llc" : "dram";
    double best = 0.0;
    for (const auto& m : p)
        if (m.op == "read" && m.threads == threads && m.level == level) best = std::max(best, m.gbps.median);
    if (best == 0.0) for (const auto& m : p) if (m.op == "read" && m.threads == threads && m.level == "dram") best = std::max(best, m.gbps.median);
    return best;
}

double ratio(double a, double b) { return b > 0.0 ? a / b : 0.0; } // 0 = no ceiling was measured

} // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--help" || k == "-h") { usage(); return 0; }
        if (i + 1 >= argc) { usage(); return 2; }
        const std::string v = argv[++i];
        if (k == "--dtypes") a.dtypes = split(v);
        else if (k == "--batch") a.batch = split_n(v);
        else if (k == "--rows") a.rows = split_n(v).at(0);
        else if (k == "--cols") a.cols = split_n(v).at(0);
        else if (k == "--threads") a.threads = split_n(v).at(0);
        else if (k == "--context") a.context = split_n(v);
        else if (k == "--head-dim") a.head_dim = split_n(v).at(0);
        else if (k == "--heads") a.heads = split_n(v).at(0);
        else if (k == "--kv-heads") a.kv_heads = split_n(v).at(0);
        else if (k == "--samples") a.samples = std::max(1, std::atoi(v.c_str()));
        else if (k == "--json") a.json = v;
        else if (k == "--isa") a.isa = v;
        else if (k == "--only") { a.linear = v == "linear"; a.attention = v == "attention"; a.threads_sweep = v == "threads"; }
        else { usage(); return 2; }
    }
    if (a.rows == 0 || a.cols == 0 || a.heads == 0 || a.kv_heads == 0 || a.heads % a.kv_heads != 0) { usage(); return 2; }

    HardwareProfile hw = HardwareProfile::probe_live();
    if (a.threads > 0) {
        hw.physical_cores = std::min(a.threads, std::max<std::size_t>(1, hw.physical_cores));
        if (hw.cores.size() > hw.physical_cores) hw.cores.resize(hw.physical_cores);
        hw.optimal_gemm_threads = hw.optimal_gemv_threads = 0;
    }
    // Kernels and ceilings of an older CPU
    std::vector<const tile::TileKernel*> kernels(tile::available_kernels().begin(), tile::available_kernels().end());
    if (!a.isa.empty()) {
        if (a.isa != "avx2" && a.isa != "avx_vnni" && a.isa != "avx512") { usage(); return 2; }
        hw.has_amx_bf16 = hw.has_amx_int8 = false;
        if (a.isa != "avx512") hw.has_avx512f = hw.has_avx512_vnni = hw.has_avx512_bf16 = false;
        if (a.isa == "avx2") hw.has_avx_vnni = false;
        std::erase_if(kernels, [&](const tile::TileKernel* t) { return !std::string_view(t->name).starts_with(a.isa == "avx512" ? "avx" : "avx2"); });
    }
    ThreadPool pool(hw);
    const std::size_t nt = pool.num_workers();
    std::printf("%s | %zu threads | L1d %zuK L2 %zuK LLC %zuM\n\n", hw.cpu_model.c_str(), nt, hw.l1d_bytes >> 10, hw.l2_bytes >> 10, hw.l3_bytes >> 20);

    if (!probes::cpu_peak_supported()) std::puts("No instruction probes for this compiler / architecture: speeds only, no ceilings.\n");
    const auto cp = probes::measure_compute_peaks(hw, pool);
    const auto mp = probes::measure_memory_peaks(hw, pool);

    bool over_peak = false;
    std::ostringstream js;
    js << "{\"cpu\":\"" << hw.cpu_model << "\",\"threads\":" << nt << ",\"compute\":[";
    std::printf("%-13s %-18s %-5s %8s %7s %6s %5s %11s %11s %6s\n", "ISA", "instruction", "type", "latency", "/cycle", "GHz", "accs", "1T Gop/s", "all Gop/s", "+-%");
    for (std::size_t i = 0; i < cp.size(); ++i) {
        const auto& p = cp[i];
        std::printf("%-13s %-18s %-5s %8.1f %7.3f %6.2f %5zu %11.0f %11.0f %6.1f\n", p.isa.c_str(), p.instruction.c_str(), p.dtype.c_str(),
                    p.latency, p.per_cycle, p.ghz, p.min_accumulators(), p.one_thread.median, p.all_threads.median, 100 * p.all_threads.dispersion);
        js << (i ? "," : "") << "{\"isa\":\"" << p.isa << "\",\"dtype\":\"" << p.dtype << "\",\"latency\":" << p.latency << ",\"per_cycle\":" << p.per_cycle
           << ",\"ghz\":" << p.ghz << ",\"one_thread\":" << p.one_thread.median << ",\"all_threads\":" << p.all_threads.median << "}";
    }
    js << "],\"memory\":[";
    std::printf("\n%-6s %-6s %8s %12s %6s %10s %6s\n", "level", "op", "threads", "KB/thread", "pages", "GB/s", "+-%");
    for (std::size_t i = 0; i < mp.size(); ++i) {
        const auto& m = mp[i];
        std::printf("%-6s %-6s %8zu %12zu %6s %10.1f %6.1f\n", m.level.c_str(), m.op.c_str(), m.threads, m.bytes_per_thread >> 10,
                    m.huge_pages ? "2M" : "4K", m.gbps.median, 100 * m.gbps.dispersion);
        js << (i ? "," : "") << "{\"level\":\"" << m.level << "\",\"op\":\"" << m.op << "\",\"threads\":" << m.threads << ",\"huge\":" << (m.huge_pages ? "true" : "false")
           << ",\"gbps\":" << m.gbps.median << "}";
    }
    js << "],\"linear\":[";

    const RuntimePlanner planner(hw);
    if (a.linear) {
        std::printf("\nLinear %zu x %zu (alternating rounds; \"row\" = row kernels only)\n%-12s %6s %-18s %10s %7s %10s %9s %7s %6s\n", a.rows, a.cols,
                    "weights", "M", "kernel", "Gop/s", "vs row", "limit", "bound by", "% peak", "+-%");
        bool first = true;
        for (const auto& name : a.dtypes) {
            const auto specs = autotune_v6::cpu_dtype_specs();
            const bool panels = name.ends_with("_panels"); // Q4_K / Q5_K / Q6_K as compact panels
            const std::string base = panels ? name.substr(0, name.size() - 7) : name;
            const auto it = std::find_if(specs.begin(), specs.end(), [&](const auto& s) { return s.name == base; });
            if (it == specs.end()) { std::printf("%-12s unknown dtype\n", name.c_str()); continue; }
            std::vector<aligned_vector<std::uint8_t>> arena;
            QuantLinearWeight w = autotune_v6::make_weight(it->fmt, a.rows, a.cols, arena, &pool);
            if (panels) w = convert_and_pack_weight(w, parse_weight_format(name), true, arena, &pool);
            if (!w.valid() || (panels && !tile::is_compact(w.format))) { std::printf("%-12s not available on this CPU\n", name.c_str()); continue; }
            const double bytes = panels ? static_cast<double>(a.rows * w.row_bytes()) : static_cast<double>(a.rows * a.cols) * it->bpe;
            for (const std::size_t M : a.batch) {
                aligned_vector<bf16> x(M * a.cols), y(M * a.rows);
                for (std::size_t i = 0; i < x.size(); ++i) x[i] = bf16::from_float(0.01f * static_cast<float>(static_cast<int>(i % 17) - 8));
                std::vector<std::string> names{"off"};
                for (const tile::TileKernel* k : kernels) names.push_back(k->name);
                std::vector<std::function<void()>> variants;
                for (const auto& kernel : names)
                    variants.push_back([&, kernel] {
                        (void)tile::select_kernel(kernel);
                        ops::linear_quant_bf16_out(mdspan2d<bf16>(y.data(), M, a.rows), mdspan2d<const bf16>(x.data(), M, a.cols), w, nullptr, planner, pool);
                    });
                const auto times = measure(variants, a);
                (void)tile::select_kernel("");
                const double gops  = 2.0 * static_cast<double>(M * a.rows * a.cols) / 1e9;
                const double t_cpu = ratio(gops, compute_ceiling(cp, name, nt > 1));
                const double t_mem = ratio(bytes / 1e9, memory_ceiling(mp, hw, bytes, nt));
                const double floor = std::max(t_cpu, t_mem);
                for (std::size_t v = 0; v < names.size(); ++v) {
                    const double s = times[v].seconds;
                    over_peak |= floor > 1.05 * s;
                    const char* label = v == 0 ? "row" : names[v].c_str();
                    std::printf("%-12s %6zu %-18s %10.1f %6.2fx %10.1f %9s %7.1f %6.1f\n", name.c_str(), M, label, gops / s, times[0].seconds / s, ratio(gops, floor),
                                floor <= 0.0 ? "-" : t_cpu >= t_mem ? "compute" : "memory", 100.0 * floor / s, 100 * times[v].spread);
                    js << (first ? "" : ",") << "{\"dtype\":\"" << name << "\",\"M\":" << M << ",\"N\":" << a.rows << ",\"K\":" << a.cols << ",\"kernel\":\"" << label
                       << "\",\"gops\":" << gops / s << ",\"limit\":" << ratio(gops, floor) << ",\"bound\":\"" << (floor <= 0.0 ? "-" : t_cpu >= t_mem ? "compute" : "memory") << "\"}";
                    first = false;
                }
            }
        }
    }
    js << "],\"threads\":[";

    // Speed against the number of threads. The pool puts fast cores first, so the slow ones join last.
    if (a.threads_sweep && nt > 1) {
        const std::size_t N = 16384, K = 2048, M = 128;
        std::vector<std::size_t> teams;
        for (std::size_t n = 1; n < nt; n = n < 8 ? n + 1 : n + n / 4) teams.push_back(n);
        if (hw.p_core_count > 0 && hw.p_core_count < nt) teams.push_back(hw.p_core_count);
        teams.push_back(nt);
        std::sort(teams.begin(), teams.end());
        teams.erase(std::unique(teams.begin(), teams.end()), teams.end());
        std::printf("\nThreads: Q4_K weights %zu x %zu, %zu fast and %zu slow cores\n%8s %22s %22s\n", N, K, hw.p_core_count, hw.e_core_count, "threads",
                    "prompt (M=128) Gop/s", "one token (M=1) Gop/s");
        std::vector<aligned_vector<std::uint8_t>> arena;
        const QuantLinearWeight w = autotune_v6::make_weight(WeightFormat::GGUF_Q4_K, N, K, arena, &pool);
        const aligned_vector<bf16> x(M * K, bf16::from_float(0.01f));
        aligned_vector<bf16> y(M * N);
        std::vector<std::function<void()>> variants;
        for (const std::size_t m : {M, std::size_t{1}})
            for (const std::size_t n : teams) {
                RuntimePlanner team = planner;
                team.set_prompt_threads(n);
                CpuDtypeKernelPolicy pol = team.policy(WeightFormat::GGUF_Q4_K);
                pol.gemv_threads = n;
                (void)team.set_shape_policy(WeightFormat::GGUF_Q4_K, N, K, true, pol);
                variants.push_back([&, team, m] {
                    ops::linear_quant_bf16_out(mdspan2d<bf16>(y.data(), m, N), mdspan2d<const bf16>(x.data(), m, K), w, nullptr, team, pool);
                });
            }
        const auto times = measure(variants, a);
        for (std::size_t i = 0; i < teams.size(); ++i) {
            const double ops1 = 2.0 * static_cast<double>(N * K) / 1e9, prompt = ops1 * static_cast<double>(M) / times[i].seconds,
                         token = ops1 / times[i + teams.size()].seconds;
            std::printf("%8zu %22.1f %22.1f\n", teams[i], prompt, token);
            js << (i ? "," : "") << "{\"threads\":" << teams[i] << ",\"prompt_gops\":" << prompt << ",\"token_gops\":" << token << "}";
        }
    }
    js << "],\"attention\":[";

    if (a.attention) {
        const std::size_t D = a.head_dim, H = a.heads, G = a.kv_heads;
        std::printf("\nAttention: %zu heads, %zu KV heads, head_dim %zu (BF16 KV)\n%-9s %8s %8s %-18s %11s %8s %11s %7s %6s\n", H, G, D, "phase", "queries", "context", "kernel", "Gop/s", "vs row", "limit", "% peak", "+-%");
        const double peak = compute_ceiling(cp, "bf16", nt > 1);
        bool first = true;
        for (const std::size_t ctx : a.context) {
            aligned_vector<bf16> k(G * ctx * D), v(G * ctx * D), q(ctx * H * D), out(ctx * H * D);
            std::mt19937 rng(7);
            std::normal_distribution<float> nd(0.0f, 0.3f);
            std::vector<bf16> pool_vals(4099);
            for (auto& x : pool_vals) x = bf16::from_float(nd(rng));
            std::size_t c = 0;
            for (auto* buf : {&k, &v, &q}) for (auto& x : *buf) x = pool_vals[c++ % pool_vals.size()];
            const mdspan3d<const bf16> kv(k.data(), G, ctx, D), vv(v.data(), G, ctx, D);
            for (const bool prefill : {true, false}) {
                const std::size_t sq = prefill ? ctx : 1, past = ctx - sq;
                std::vector<std::string> names{"off"};
                if (prefill) for (const tile::TileKernel* tk : kernels) names.push_back(tk->name);
                std::vector<std::function<void()>> variants;
                for (const auto& kernel : names)
                    variants.push_back([&, kernel] {
                        (void)tile::select_kernel(kernel);
                        ops::flash_gqa_bf16(mdspan2d<bf16>(out.data(), sq, H * D), mdspan2d<const bf16>(q.data(), sq, H * D), kv, vv, past, H, G, D, planner, pool);
                    });
                const auto times = measure(variants, a);
                (void)tile::select_kernel("");
                // Causal: 4 * D operations per (query, key) pair and head
                const double pairs = prefill ? 0.5 * static_cast<double>(ctx) * static_cast<double>(ctx + 1) : static_cast<double>(ctx);
                const double gops  = 4.0 * static_cast<double>(D * H) * pairs / 1e9;
                const double bytes = static_cast<double>(2 * G * ctx * D * sizeof(bf16));
                const double floor = std::max(ratio(gops, peak), ratio(bytes / 1e9, memory_ceiling(mp, hw, bytes, nt)));
                for (std::size_t v = 0; v < names.size(); ++v) {
                    const double s = times[v].seconds;
                    over_peak |= floor > 1.05 * s;
                    const char* kernel = v == 0 ? "row" : names[v].c_str();
                    std::printf("%-9s %8zu %8zu %-18s %11.1f %7.2fx %11.1f %7.1f %6.1f\n", prefill ? "prefill" : "decode", sq, ctx, kernel, gops / s,
                                times[0].seconds / s, ratio(gops, floor), 100.0 * floor / s, 100 * times[v].spread);
                    js << (first ? "" : ",") << "{\"queries\":" << sq << ",\"context\":" << ctx << ",\"kernel\":\"" << kernel << "\",\"gops\":" << gops / s << ",\"limit\":" << ratio(gops, floor) << "}";
                    first = false;
                }
            }
        }
    }
    js << "]}";
    if (over_peak) std::puts("\nSome results are above 100% of the limit: the CPU ran slower while the limits were measured. Compare \"vs row\", or run again.");
    if (!a.json.empty()) {
        std::ofstream f(a.json);
        f << js.str() << "\n";
        if (!f) { std::fprintf(stderr, "cannot write %s\n", a.json.c_str()); return 1; }
    }
    return 0;
}

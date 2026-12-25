#pragma once
// drex_cli --mode report: one command that measures this machine and writes report.json (schema "drex-bench/1", which
// python -m python.benchmarks next | render read). It holds
//   the machine and its instruction and memory ceilings, what dreX chose for each device mode,
//   prompts, generation, both together and serving for cpu, gpu and all,
//   the same workloads on llama.cpp when the folder of its programs is given.
// Engines take turns in every round, in reversed order every second round: heat and other programs then meet all of them alike.
// The file names the CPU, the GPUs and the model file. It holds no user name, computer name or folder.

#include "drex/common/json_write.hpp"
#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/profiler/probes/cpu_peak.hpp"
#include "drex/version.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace drex_report {

namespace fs = std::filesystem;
using drex::json::Array;
using drex::json::Object;
using drex::json::Value;

struct Options {
    fs::path    model, profile, llama_dir, out = "report.json";
    std::string modes = "cpu,gpu,all";
    bool        quick = false;                // 2 rounds of short prompts
    int         rounds = 0;                   // 0 = 3, or 2 when quick
};

struct Workload {
    std::string kind;                         // pp | tg | pg | serve
    std::size_t prompt = 1, output = 0, clients = 1;
    std::string name() const {
        if (kind == "pp") return "pp" + std::to_string(prompt);
        if (kind == "tg") return "tg" + std::to_string(output);
        const std::string s = kind + std::to_string(prompt) + "," + std::to_string(output);
        return clients > 1 ? s + "@b" + std::to_string(clients) : s;
    }
    std::string first_name() const { return "ttft" + std::to_string(prompt) + (clients > 1 ? "@b" + std::to_string(clients) : ""); }
};

struct Engine {
    std::string id, label, family, version;
    Object      meta;
    std::map<std::string, std::vector<double>> samples;
    std::map<std::string, std::string>         errors;
    std::vector<std::string>                   order;       // workloads in the order they were measured
    void add(const std::string& w, double rate) {
        if (!(rate > 0.0)) return;
        if (!samples.count(w)) order.push_back(w);
        samples[w].push_back(rate);
    }
};

inline double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// The prompts of python/benchmarks/engines/base.py
inline std::vector<std::size_t> prompt_tokens(std::size_t n, std::size_t seq = 0) {
    std::vector<std::size_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = 100 + (i + 7 * seq) % 50;
    return v;
}
// Serving: other tokens for every client and round, or the prefix cache would answer the second round
inline std::vector<std::size_t> fresh_prompt(std::size_t n, std::size_t vocab) {
    static std::uint64_t state = 0x9E3779B97F4A7C15ull;
    std::vector<std::size_t> v(n);
    for (auto& t : v) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        t = 300 + static_cast<std::size_t>(state >> 33) % (std::max<std::size_t>(512, vocab) - 400);
    }
    return v;
}

// Timed runs of a workload in one round, the same number for every engine; a round counts as one sample, their mean
inline int repetitions(bool gpu) { return gpu ? 8 : 2; }

inline bool run_single(drex::DrexRuntime& rt, const Workload& w, double& rate) {
    drex::SamplingParams greedy;
    greedy.temperature = 0.0f;
    rt.reset();
    const auto prompt = prompt_tokens(w.kind == "tg" ? 1 : w.prompt);
    auto t = std::chrono::steady_clock::now();
    auto tok = rt.prefill(prompt, greedy);
    if (!tok) return false;
    std::size_t steps = w.kind == "pg" ? w.output - 1 : w.kind == "tg" ? w.output : 0; // the prompt already gave the first token
    if (w.kind == "tg") t = std::chrono::steady_clock::now();
    for (; steps > 0; --steps)
        if (tok = rt.decode_next(*tok, greedy); !tok) return false;
    rate = static_cast<double>(w.kind == "tg" ? w.output : w.prompt + w.output) / seconds_since(t);
    return true;
}

// All clients send one request at the same moment. The rate counts prompt and output tokens, like llama-batched-bench.
inline bool run_serving(drex::ContinuousBatchScheduler& sched, const Workload& w, std::size_t vocab, double& rate, double& first) {
    std::mutex mu;
    std::condition_variable cv;
    std::size_t done = 0, tokens = 0;
    bool ok = true;
    std::vector<double> firsts(w.clients, 0.0);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t c = 0; c < w.clients; ++c) {
        drex::ContinuousBatchScheduler::GenerationRequest g;
        g.prompt_tokens = fresh_prompt(w.prompt, vocab);
        g.max_new_tokens = w.output;
        g.ignore_eos = true;                       // llama-batched-bench does not stop early either
        g.sampling.temperature = 0.0f;
        g.on_delta = [&, c](std::string_view, bool finished, std::string_view why, std::size_t, std::size_t n) {
            std::lock_guard<std::mutex> lk(mu);
            if (n > 0 && firsts[c] == 0.0) firsts[c] = seconds_since(t0);
            if (!finished) return;
            tokens += w.prompt + n;
            ok = ok && why != "error" && why != "cancelled";
            ++done;
            cv.notify_all();
        };
        (void)sched.submit(std::move(g));
    }
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return done == w.clients; });
    rate = static_cast<double>(tokens) / seconds_since(t0);
    std::sort(firsts.begin(), firsts.end());
    first = firsts[firsts.size() / 2];
    return ok;
}

// ---- llama.cpp ----

inline std::string run_program(const fs::path& exe, const std::string& args) {
    std::string cmd = "\"" + exe.string() + "\" " + args;
#if defined(_WIN32)
    cmd = "\"" + cmd + " 2>NUL\"";            // cmd.exe removes the outer quotes
    FILE* p = _popen(cmd.c_str(), "rb");
#else
    cmd += " 2>/dev/null";
    FILE* p = popen(cmd.c_str(), "r");
#endif
    if (!p) return {};
    std::string out;
    char buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof(buf), p)) > 0;) out.append(buf, n);
#if defined(_WIN32)
    _pclose(p);
#else
    pclose(p);
#endif
    return out;
}

inline fs::path llama_program(const fs::path& dir, const char* name) {
#if defined(_WIN32)
    return dir / (std::string(name) + ".exe");
#else
    return dir / name;
#endif
}

inline double num(const Value& v, const char* key) {
    const Value* x = v.get(key);
    return x ? x->as_double(0.0) : 0.0;
}

inline std::vector<Value> llama_bench(const Options& o, const std::string& args) {
    const std::string txt = run_program(llama_program(o.llama_dir, "llama-bench"), "-m \"" + o.model.string() + "\" " + args + " --delay 0 -o json");
    const auto at = txt.find('[');
    auto rows = drex::json::Parser(at == std::string::npos ? std::string_view{} : std::string_view(txt).substr(at)).parse();
    if (!rows || !rows->is_array()) return {};
    return {rows->as_array().begin(), rows->as_array().end()};
}

// What llama.cpp runs with. On the CPU its best thread count differs between prompts and generation and from machine to machine,
// so it is measured: a rival with a poor setting would make dreX look better than it is.
// "-dev none": without it a llama.cpp built for a GPU sends large products there even with no layer on the GPU.
struct LlamaSetup {
    std::size_t prompt = 0, decode = 0, both = 0; // threads for pp, tg and pg
    bool        flash  = false;
};

inline LlamaSetup tune_llama_cpu(const Options& o, const drex::HardwareProfile& hw) {
    const std::size_t all = std::max<std::size_t>(1, hw.physical_cores);
    const std::size_t fast = hw.p_core_count > 0 && hw.e_core_count > 0 ? hw.p_core_count : all;
    std::vector<std::size_t> counts{(fast + 1) / 2, (3 * fast + 3) / 4, fast, all, std::max<std::size_t>(all, hw.logical_cores)};
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    LlamaSetup s{fast, fast, fast, false};
    // Every trial runs forwards and backwards: a laptop gets slower as it warms up, and the first setting would win
    double fa[2] = {};
    for (const char* order : {"0,1", "1,0"})
        for (const auto& r : llama_bench(o, "-ngl 0 -dev none -p 1024 -n 0 -r 1 -t " + std::to_string(fast) + " -fa " + order)) {
            const Value* v = r.get("flash_attn");
            fa[v && (v->is_bool() ? v->as_bool(false) : v->as_double(0.0) > 0.0)] += num(r, "avg_ts");
        }
    s.flash = fa[1] > fa[0];
    std::map<std::size_t, double> pp, tg;
    for (int pass = 0; pass < 2; ++pass) {
        std::string csv;
        for (const auto c : counts) csv += (csv.empty() ? "" : ",") + std::to_string(c);
        for (const auto& r : llama_bench(o, std::string("-ngl 0 -dev none -p 512 -n 32 -r 1 -fa ") + (s.flash ? "1" : "0") + " -t " + csv))
            (num(r, "n_gen") > 0.0 ? tg : pp)[static_cast<std::size_t>(num(r, "n_threads"))] += num(r, "avg_ts");
        std::reverse(counts.begin(), counts.end());
    }
    double best_pp = 0.0, best_tg = 0.0, best_both = 0.0;
    for (const auto c : counts) {
        if (!(pp[c] > 0.0 && tg[c] > 0.0)) continue;
        const double both = 1.0 / (512.0 / pp[c] + 64.0 / tg[c]);
        if (pp[c] > best_pp) { best_pp = pp[c]; s.prompt = c; }
        if (tg[c] > best_tg) { best_tg = tg[c]; s.decode = c; }
        if (both > best_both) { best_both = both; s.both = c; }
    }
    return s;
}

inline void run_llama(Engine& e, const Options& o, const std::vector<Workload>& ws, const LlamaSetup& s) {
    const bool gpu = e.id != "llamacpp-cpu";
    std::string pp, tg, pg;
    std::size_t max_ctx = 0;
    std::string npl;
    const Workload* serve = nullptr;
    for (const auto& w : ws) {
        if (w.kind == "pp") pp += (pp.empty() ? "" : ",") + std::to_string(w.prompt);
        else if (w.kind == "tg") tg += (tg.empty() ? "" : ",") + std::to_string(w.output);
        else if (w.kind == "pg") pg += " -pg " + std::to_string(w.prompt) + "," + std::to_string(w.output);
        else {
            serve = &w;
            npl += (npl.empty() ? "" : ",") + std::to_string(w.clients);
            max_ctx = std::max(max_ctx, w.clients * (w.prompt + w.output));
        }
    }
    const std::string flags = std::string(gpu ? "-ngl 99 -fa 1" : s.flash ? "-ngl 0 -dev none -fa 1" : "-ngl 0 -dev none -fa 0") +
                              " -r " + std::to_string(repetitions(gpu)) + " -t ";
    std::vector<Value> rows;
    const auto bench = [&](std::size_t threads, const std::string& what) {
        const auto got = llama_bench(o, flags + std::to_string(threads) + what);
        rows.insert(rows.end(), got.begin(), got.end());
    };
    if (gpu) bench(s.decode, " -p " + (pp.empty() ? "0" : pp) + " -n " + (tg.empty() ? "0" : tg) + pg);
    else {
        if (!pp.empty()) bench(s.prompt, " -p " + pp + " -n 0");
        if (!tg.empty()) bench(s.decode, " -p 0 -n " + tg);
        if (!pg.empty()) bench(s.both, " -p 0 -n 0" + pg);
    }
    if (rows.empty()) { for (const auto& w : ws) e.errors[w.name()] = "llama-bench gave no result"; return; }
    for (const auto& r : rows) {
        const auto p = static_cast<std::size_t>(num(r, "n_prompt")), n = static_cast<std::size_t>(num(r, "n_gen"));
        e.add(Workload{n == 0 ? "pp" : p == 0 ? "tg" : "pg", std::max<std::size_t>(1, p), n, 1}.name(), num(r, "avg_ts"));
        if (e.version.empty())
            if (const auto* v = r.get("build_number")) e.version = "build " + std::to_string(static_cast<long long>(v->as_double(0.0)));
        if (const auto* v = r.get("backends"); v && v->is_string() && !e.meta.count("backends")) e.meta["backends"] = Value{v->as_string()};
    }
    if (!serve) return;
    // On a GPU every number of clients runs twice, and the first pass is dropped: Vulkan compiles its shaders in there
    const std::string clients = gpu ? npl + "," + npl : npl;
    std::size_t warm_up = gpu ? static_cast<std::size_t>(std::count(npl.begin(), npl.end(), ',')) + 1 : 0;
    const std::string jl = run_program(llama_program(o.llama_dir, "llama-batched-bench"),
                                       "-m \"" + o.model.string() + "\" -ngl " + (gpu ? "99" : "0 -dev none") + " -t " + std::to_string(s.decode) + " -tb " +
                                           std::to_string(s.prompt) + (gpu || s.flash ? " -fa on" : " -fa off") + " -c " + std::to_string(max_ctx + 64) + " -npp " +
                                           std::to_string(serve->prompt) + " -ntg " + std::to_string(serve->output) + " -npl " + clients + " --output-format jsonl");
    std::istringstream lines(jl);
    for (std::string line; std::getline(lines, line);) {
        const auto b = line.find('{');
        if (b == std::string::npos) continue;
        auto r = drex::json::Parser(std::string_view(line).substr(b)).parse();
        if (!r || !r->get("speed")) continue;
        if (warm_up > 0) { --warm_up; continue; }
        const Workload w{"serve", static_cast<std::size_t>(num(*r, "pp")), static_cast<std::size_t>(num(*r, "tg")), static_cast<std::size_t>(num(*r, "pl"))};
        e.add(w.name(), num(*r, "speed"));
        if (const double t = num(*r, "t_pp"); t > 0.0) e.add(w.first_name(), 1.0 / t);
    }
}

// ---- dreX ----

inline void run_drex(Engine& e, const Options& o, const std::vector<Workload>& ws, bool first_round) {
    drex::RuntimeOptions ro;
    ro.hw_profile_path = o.profile;
    ro.max_seq_len = 2048 + 256;
    std::size_t clients = 1, serve_ctx = 0;
    for (const auto& w : ws) {
        ro.max_seq_len = std::max(ro.max_seq_len, w.prompt + w.output + 64);
        if (w.kind == "serve") { clients = std::max(clients, w.clients); serve_ctx = std::max(serve_ctx, w.prompt + w.output + 16); }
    }
    ro.hw_mask = drex::hal::parse_hw_mask(e.id.substr(5));
    ro.enable_hetero = ro.hw_mask != drex::hal::kMaskCPU;
    ro.speculate = false;                      // the prompts are made up: guesses would measure how repetitive they are
    const auto fail = [&](const std::string& why) { for (const auto& w : ws) e.errors.emplace(w.name(), why); };
    {
        drex::DrexRuntime rt(ro);
        if (auto st = rt.load_model(o.model); !st) { fail(st.error().message); return; }
        if (first_round) {
            e.meta["placement"] = Value{rt.placement_summary()};
            e.meta["strategy"] = Value{rt.strategy_summary()};
            e.meta["ready_after_s"] = Value{rt.ready_report().total_s()};
        }
        for (const auto& w : ws) {
            if (w.kind == "serve") continue;
            // The first run warms caches and clocks. A prompt can take 10 ms, and one such sample says little.
            double rate = 0.0, sum = 0.0;
            const int reps = repetitions(ro.hw_mask != drex::hal::kMaskCPU);
            bool ok = run_single(rt, w, rate);
            for (int i = 0; i < reps && ok; ++i) {
                ok = run_single(rt, w, rate);
                sum += rate;
            }
            if (ok) e.add(w.name(), sum / reps);
            else e.errors.emplace(w.name(), "failed");
        }
    }
    if (serve_ctx == 0) return;
    drex::BpeTokenizer tok;
    if (o.model.extension() == ".gguf") {
        if (auto g = drex::GgufArchive::open(o.model, false)) (void)tok.load_from_gguf(*g);
    } else {
        (void)tok.load_from_tokenizer_json(o.model / "tokenizer.json");
    }
    ro.max_batch_size = clients;
    ro.max_seq_len = std::max<std::size_t>(1024, serve_ctx);
    ro.tuning.server_batch = clients;
    drex::DrexRuntime rt(ro);
    if (auto st = rt.load_model(o.model); !st) { fail(st.error().message); return; }
    drex::ServingOptions so;
    so.speculate = false;
    drex::ContinuousBatchScheduler sched(&rt, tok.is_loaded() ? &tok : nullptr, clients, ro.max_seq_len, clients * (serve_ctx / 16 + 2) * 2, 16, so);
    sched.start();
    drex::ThreadPool::unpin_current_thread();
    for (const auto& w : ws) {
        if (w.kind != "serve") continue;
        double rate = 0.0, first = 0.0;
        if (run_serving(sched, w, rt.vocab_size(), rate, first) && run_serving(sched, w, rt.vocab_size(), rate, first)) {
            e.add(w.name(), rate);
            if (first > 0.0) e.add(w.first_name(), 1.0 / first);
        } else {
            e.errors.emplace(w.name(), "failed");
        }
    }
    sched.stop();
}

// ---- the file ----

inline Value results_json(const Engine& e) {
    Object res, err;
    for (const auto& [w, v] : e.samples) {
        double mean = 0.0, var = 0.0;
        for (double x : v) mean += x / static_cast<double>(v.size());
        for (double x : v) var += (x - mean) * (x - mean);
        Array s;
        for (double x : v) s.push_back(Value{x});
        res[w] = Value{Object{{"samples", Value{s}}, {"mean", Value{mean}}, {"std", Value{v.size() > 1 ? std::sqrt(var / static_cast<double>(v.size() - 1)) : 0.0}}}};
    }
    for (const auto& [w, why] : e.errors) err[w] = Value{why};
    return Value{Object{{"label", Value{e.label}}, {"family", Value{e.family}}, {"version", Value{e.version}}, {"meta", Value{e.meta}},
                        {"results", Value{res}}, {"errors", Value{err}}}};
}

inline Value machine_json(const drex::HardwareProfile& hw, const std::vector<std::string>& gpus, drex::ThreadPool& pool) {
    Object m, ceilings;
#if defined(_WIN32)
    m["os"] = Value{std::string("Windows")};
#elif defined(__ANDROID__)
    m["os"] = Value{std::string("Android")};
#elif defined(__APPLE__)
    m["os"] = Value{std::string("macOS")};
#else
    m["os"] = Value{std::string("Linux")};
#endif
    m["cpu"] = Value{hw.cpu_model};
    m["cores_physical"] = Value{static_cast<double>(hw.physical_cores)};
    m["cores_logical"] = Value{static_cast<double>(hw.logical_cores)};
    m["cores_fast"] = Value{static_cast<double>(hw.p_core_count)};
    m["isa"] = Value{std::string(drex::isa_name(hw.best_isa))};
    Array acc;
    for (const auto& g : gpus) acc.push_back(Value{Object{{"name", Value{g}}}});
    m["accelerators"] = Value{acc};
    if (drex::probes::cpu_peak_supported()) {
        drex::probes::PeakOptions po;
        po.samples = 5;
        for (const auto& p : drex::probes::measure_compute_peaks(hw, pool, po)) ceilings[p.isa + "_" + p.dtype + "_gops"] = Value{p.all_threads.median};
        double read = 0.0;
        for (const auto& p : drex::probes::measure_memory_peaks(hw, pool, po))
            if (p.level == "dram" && p.op == "read") read = std::max(read, p.gbps.median);
        ceilings["dram_read_gbps"] = Value{read};
    }
    m["ceilings"] = Value{ceilings};
    return Value{m};
}

inline int run(const Options& o) {
    if (o.model.empty() || !fs::exists(o.model)) { std::cerr << "report: --model <file> is required\n"; return 1; }
    const bool llama = !o.llama_dir.empty();
    if (llama && !fs::exists(llama_program(o.llama_dir, "llama-bench"))) { std::cerr << "report: no llama-bench in the folder given with --llama-bin\n"; return 1; }
    {   // a wrong path must not show up after a quarter of an hour
        std::error_code ec;
        if (o.out.has_parent_path()) fs::create_directories(o.out.parent_path(), ec);
        std::ofstream f(o.out, std::ios::binary | std::ios::app);
        if (!f) { std::cerr << "report: cannot write " << o.out.string() << "\n"; return 1; }
    }
    const auto t0 = std::chrono::steady_clock::now();
    drex::HardwareProfile hw = drex::HardwareProfile::probe_live();
    if (!o.profile.empty())
        if (auto p = drex::HardwareProfile::load_json(o.profile)) hw = *p;
    auto& reg = drex::hal::BackendRegistry::instance();
    reg.discover_all();
    std::vector<std::string> gpus;
    bool gpu = false, other = false;
    for (auto* b : reg.available_backends()) {
        const std::string n = b->caps().name;
        if (std::find(gpus.begin(), gpus.end(), n) == gpus.end()) gpus.push_back(n);
        (b->device_class() == drex::hal::DeviceClass::GPU ? gpu : other) = true;
    }
    std::cout << "Machine: " << hw.cpu_model;
    for (const auto& g : gpus) std::cout << " + " << g;
    std::cout << "\n[1/3] What the hardware can do...\n" << std::flush;
    Value machine;
    {
        drex::ThreadPool pool(hw);
        machine = machine_json(hw, gpus, pool);
    }

    std::vector<Workload> ws;
    for (std::size_t p : o.quick ? std::vector<std::size_t>{128, 512} : std::vector<std::size_t>{128, 512, 2048}) ws.push_back({"pp", p, 0, 1});
    ws.push_back({"tg", 1, 64, 1});
    ws.push_back({"pg", 512, 64, 1});
    for (std::size_t c : {1, 4, 8}) ws.push_back({"serve", 128, 64, c});

    std::vector<Engine> engines;
    std::stringstream modes(o.modes);
    for (std::string m; std::getline(modes, m, ',');) {
        if ((m == "gpu" && !gpu) || (m == "all" && !gpu && !other) || m.empty()) continue;
        engines.push_back({"drex-" + m, "dreX " + m, "drex", DREX_VERSION_STRING, {}, {}, {}, {}});
        if (llama && m == "cpu") engines.push_back({"llamacpp-cpu", "llama.cpp CPU", "llama.cpp", "", {}, {}, {}, {}});
        if (llama && m == "gpu") engines.push_back({"llamacpp-gpu", "llama.cpp GPU", "llama.cpp", "", {}, {}, {}, {}});
    }
    const int rounds = o.rounds > 0 ? o.rounds : o.quick ? 2 : 3;
    const std::size_t fast = hw.p_core_count > 0 && hw.e_core_count > 0 ? hw.p_core_count : hw.physical_cores;
    LlamaSetup on_gpu{fast, fast, fast, true}, on_cpu = on_gpu;
    if (std::any_of(engines.begin(), engines.end(), [](const Engine& e) { return e.id == "llamacpp-cpu"; })) {
        on_cpu = tune_llama_cpu(o, hw);
        std::printf("      llama.cpp on the CPU is fastest with %zu threads for prompts and %zu for generation, flash attention %s\n",
                    on_cpu.prompt, on_cpu.decode, on_cpu.flash ? "on" : "off");
    }
    std::cout << "[2/3] Measuring " << engines.size() << " engines, " << rounds << " rounds...\n" << std::flush;
    for (int r = 0; r < rounds; ++r)
        for (std::size_t k = 0; k < engines.size(); ++k) {
            Engine& e = engines[r % 2 ? engines.size() - 1 - k : k];
            const auto t = std::chrono::steady_clock::now();
            if (e.family == "drex") run_drex(e, o, ws, r == 0);
            else run_llama(e, o, ws, e.id == "llamacpp-cpu" ? on_cpu : on_gpu);
            std::printf("  round %d  %-14s %5.0f s\n", r + 1, e.label.c_str(), seconds_since(t));
            std::fflush(stdout);
        }

    Object eng, config;
    for (const auto& e : engines) eng[e.id] = results_json(e);
    config["rounds"] = Value{static_cast<double>(rounds)};
    config["llama_threads"] = Value{static_cast<double>(on_cpu.decode)};
    config["llama_prompt_threads"] = Value{static_cast<double>(on_cpu.prompt)};
    config["llama_flash_attention"] = Value{on_cpu.flash};
    char created[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(created, sizeof(created), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::error_code ec;
    const auto size = fs::is_directory(o.model) ? 0 : fs::file_size(o.model, ec);
    const Value doc{Object{{"schema", Value{std::string("drex-bench/1")}}, {"created", Value{std::string(created)}},
                           {"title", Value{o.model.filename().string() + ": drex_cli --mode report"}}, {"machine", machine},
                           {"model", Value{Object{{"name", Value{o.model.filename().string()}}, {"size_bytes", Value{static_cast<double>(size)}}}}},
                           {"config", Value{config}}, {"engines", Value{eng}}}};
    std::string text;
    drex::json::write_value(text, doc, 1);
    {
        std::ofstream f(o.out, std::ios::binary | std::ios::trunc);
        f << text << "\n";
        if (!f.flush()) { std::cerr << "report: cannot write " << o.out.string() << "\n"; return 1; }
    }

    std::cout << "[3/3] Tokens per second (ttft: first tokens per second and client)\n\n" << "workload          ";
    for (const auto& e : engines) std::printf("%16s", e.label.c_str());
    std::puts("");
    std::vector<std::string> names;
    for (const auto& w : ws) names.push_back(w.name());
    for (const auto& w : ws) if (w.kind == "serve") names.push_back(w.first_name());
    bool complete = true;
    for (const auto& n : names) {
        std::printf("%-18s", n.c_str());
        for (const auto& e : engines) {
            const auto it = e.samples.find(n);
            if (it == e.samples.end()) { std::printf("%16s", "-"); complete = complete && e.family != "drex"; continue; }
            double mean = 0.0;
            for (double x : it->second) mean += x / static_cast<double>(it->second.size());
            std::printf(mean < 100.0 ? "%16.1f" : "%16.0f", mean);
        }
        std::puts("");
    }
    std::printf("\nWritten to %s after %.0f s\n", o.out.string().c_str(), seconds_since(t0));
    for (const auto& e : engines)
        for (const auto& [w, why] : e.errors) std::printf("  %s %s: %s\n", e.label.c_str(), w.c_str(), why.c_str());
    return complete ? 0 : 1;
}

} // namespace drex_report

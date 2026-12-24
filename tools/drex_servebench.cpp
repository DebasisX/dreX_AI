// Load generator for ContinuousBatchScheduler, without HTTP: what batching gains, and what other users pay for it.
//
//   closed    N clients, each sends its next request when the last one is finished
//   arrivals  requests arrive at random (Poisson) at a given rate, whether or not earlier ones are finished
//
// Reports tokens per second, time to the first token, and the gaps between the tokens of a request (median, 95%, longest).
#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Args {
    std::string model, hw = "all", tune;
    std::string strategy_report;        // file for every candidate and measurement
    std::vector<double> clients{1, 4, 8}, rates;
    std::size_t prompt = 128, gen = 64, requests = 0, shared = 0, max_batch = 16, max_seq = 2048, kv_blocks = 2048;
    double spread = 0.0, prompt_step_ms = 200.0;
    bool prefix_cache = true;
    bool slots = true;
    bool speculate = false; // the prompts are random tokens: what a model repeats after them says nothing about real text
};

void usage() {
    std::puts("drex_servebench --model <file> [--clients 1,4,8] [--rate 2,4] [--requests N] [--prompt 128] [--gen 64]\n"
              "                [--spread 0.5] [--shared N] [--max-batch 16] [--max-seq 2048] [--kv-blocks 2048] [--hw cpu|all] [--tune MODE]\n"
              "                [--prompt-step-ms 200] [--prefix-cache on|off] [--speculate off|on] [--slots on|off] [--strategy-report FILE]\n"
              "--clients: closed loop, one run per number.   --rate: random arrivals per second, one run per number.\n"
              "--spread:  prompt and output lengths vary by up to this fraction.   --shared: first N prompt tokens are the same.\n"
              "--requests: per run (default: 4 per client, or 32 for --rate).");
}

std::vector<double> list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, ',');) if (!x.empty()) v.push_back(std::atof(x.c_str()));
    return v;
}

struct Request {
    std::vector<std::size_t> prompt;
    std::size_t gen = 0;
    double due = 0.0;                       // seconds after the start of the run (arrivals only)
};
struct Trace {
    double sent = 0.0;
    std::vector<double> at;                 // time of each delivery
    std::size_t tokens = 0, prompt = 0;
    std::string reason;
};

double pick(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size())))];
}

void run(drex::ContinuousBatchScheduler& sched, const std::vector<Request>& reqs, std::size_t clients, const std::string& label) {
    std::vector<Trace> traces(reqs.size());
    std::mutex mu;
    std::condition_variable cv;
    std::size_t done = 0;
    const auto t0 = Clock::now();
    const auto now = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        if (clients > 0) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return i - done < clients; });
        } else {
            std::this_thread::sleep_until(t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(reqs[i].due)));
        }
        drex::ContinuousBatchScheduler::GenerationRequest g;
        g.prompt_tokens = reqs[i].prompt;
        g.max_new_tokens = reqs[i].gen;
        g.ignore_eos = true;                       // the lengths asked for, whatever the model says
        {
            std::lock_guard<std::mutex> lk(mu);
            traces[i].sent = clients > 0 ? now() : reqs[i].due; // a late sender must not hide waiting time
        }
        g.on_delta = [&, i](std::string_view, bool finished, std::string_view reason, std::size_t prompt, std::size_t tokens) {
            std::lock_guard<std::mutex> lk(mu);
            Trace& t = traces[i];
            if (tokens > t.tokens) t.at.push_back(now());
            t.tokens = std::max(t.tokens, tokens);
            t.prompt = prompt;
            if (finished) { t.reason = std::string(reason); ++done; cv.notify_all(); }
        };
        (void)sched.submit(std::move(g));
    }
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return done == reqs.size(); });
    }
    const double total = now();
    std::vector<double> first, gaps, whole;
    std::size_t out = 0, in = 0, cut = 0, failed = 0;
    for (std::size_t i = 0; i < traces.size(); ++i) {
        const Trace& t = traces[i];
        out += t.tokens;
        in += t.prompt;
        failed += t.reason == "error" || t.reason == "cancelled";
        cut += t.reason == "length" && t.tokens < reqs[i].gen;
        if (t.at.empty()) continue;
        first.push_back((t.at.front() - t.sent) * 1e3);
        whole.push_back(t.at.back() - t.sent);
        for (std::size_t k = 1; k < t.at.size(); ++k) gaps.push_back((t.at[k] - t.at[k - 1]) * 1e3);
    }
    std::printf("%-12s %7.1f %8.1f | %7.0f %7.0f | %6.1f %6.1f %7.1f | %6.2f | %zu", label.c_str(), static_cast<double>(out) / total,
                static_cast<double>(in + out) / total, pick(first, 0.5), pick(first, 0.95), pick(gaps, 0.5), pick(gaps, 0.95), pick(gaps, 1.0),
                pick(whole, 0.5), reqs.size());
    if (cut) std::printf("  %zu CUT SHORT", cut);
    if (failed) std::printf("  %zu FAILED", failed);
    std::puts("");
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--help" || k == "-h" || i + 1 >= argc) { usage(); return k == "--help" || k == "-h" ? 0 : 2; }
        const std::string v = argv[++i];
        const auto n = static_cast<std::size_t>(std::strtoull(v.c_str(), nullptr, 10));
        if (k == "--model") a.model = v;
        else if (k == "--clients") a.clients = list(v);
        else if (k == "--rate") { a.rates = list(v); a.clients.clear(); }
        else if (k == "--requests") a.requests = n;
        else if (k == "--prompt") a.prompt = std::max<std::size_t>(1, n);
        else if (k == "--gen") a.gen = std::max<std::size_t>(1, n);
        else if (k == "--spread") a.spread = std::clamp(std::atof(v.c_str()), 0.0, 0.95);
        else if (k == "--shared") a.shared = n;
        else if (k == "--max-batch") a.max_batch = std::max<std::size_t>(1, n);
        else if (k == "--max-seq") a.max_seq = n;
        else if (k == "--kv-blocks") a.kv_blocks = n;
        else if (k == "--prompt-step-ms") a.prompt_step_ms = std::atof(v.c_str());
        else if (k == "--prefix-cache") a.prefix_cache = v != "off";
        else if (k == "--speculate") a.speculate = v != "off";
        else if (k == "--slots") a.slots = v != "off";
        else if (k == "--hw") a.hw = v;
        else if (k == "--tune") a.tune = v;
        else if (k == "--strategy-report") a.strategy_report = v;
        else { usage(); return 2; }
    }
    if (a.model.empty()) { usage(); return 2; }

    drex::BpeTokenizer tok;
    const std::filesystem::path path(a.model);
    bool ok = false;
    if (path.extension() == ".gguf") {
        auto g = drex::GgufArchive::open(path, false);
        ok = g && tok.load_from_gguf(*g);
    } else {
        ok = tok.load_from_tokenizer_json(path / "tokenizer.json");
    }
    if (!ok) { std::cerr << "No tokenizer in " << a.model << "\n"; return 1; }

    drex::RuntimeOptions o;
    o.max_seq_len = a.max_seq;
    o.max_batch_size = a.max_batch;
    o.hw_mask = drex::hal::parse_hw_mask(a.hw);
    o.enable_hetero = o.hw_mask != drex::hal::kMaskCPU;
    o.tuning.server_batch = a.max_batch;
    if (!a.tune.empty()) o.tune = drex::strategy::parse_tune_mode(a.tune);
    drex::DrexRuntime rt(o);
    if (auto st = rt.load_model(path); !st) { std::cerr << "Load failed: " << st.error().message << "\n"; return 1; }
    if (!a.strategy_report.empty()) std::ofstream(a.strategy_report, std::ios::binary) << rt.strategy_report() << "\n";
    drex::ContinuousBatchScheduler sched(&rt, &tok, a.max_batch, a.max_seq, a.kv_blocks, 16, {a.prompt_step_ms, a.prefix_cache, a.speculate, a.slots});
    const auto t0 = std::chrono::steady_clock::now();
    sched.start();
    std::printf("ready after %.2f s: model %.2f s, every batch size %.2f s\n", rt.ready_report().total_s() + std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                rt.ready_report().total_s(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    drex::ThreadPool::unpin_current_thread();

    // The same requests for every engine version: fixed seed, token ids without a meaning
    const std::size_t vocab = std::max<std::size_t>(512, rt.vocab_size());
    const auto make = [&](std::size_t n, double rate, unsigned seed) {
        std::mt19937 rng(seed);
        std::vector<Request> r(n);
        double t = 0.0;
        const auto vary = [&](std::size_t x) {
            const double u = 2.0 * static_cast<double>(rng() % 10001) / 10000.0 - 1.0;
            return std::max<std::size_t>(1, static_cast<std::size_t>(static_cast<double>(x) * (1.0 + a.spread * u)));
        };
        std::mt19937 same(99);
        std::vector<std::size_t> prefix(a.shared);
        for (auto& x : prefix) x = 300 + same() % (vocab - 400);
        for (auto& q : r) {
            q.prompt.resize(vary(a.prompt));
            for (std::size_t k = 0; k < q.prompt.size(); ++k) q.prompt[k] = k < prefix.size() ? prefix[k] : 300 + rng() % (vocab - 400);
            q.gen = vary(a.gen);
            if (rate > 0.0) t += -std::log(1.0 - static_cast<double>(rng() % 1000000) / 1e6) / rate;
            q.due = t;
        }
        return r;
    };
    std::printf("prompt %zu, output %zu tokens, spread %.0f%%, shared prefix %zu, at most %zu sequences at once\n\n", a.prompt, a.gen, 100.0 * a.spread, a.shared, a.max_batch);
    std::puts("             tokens/s          | first token (ms) | gap between tokens  | request|");
    std::puts("load          output    total  |  median     95%  | median   95% longest| s (med)| requests");
    for (const double c : a.clients) {
        const auto n = std::max<std::size_t>(1, static_cast<std::size_t>(c));
        run(sched, make(a.requests ? a.requests : 4 * n, 0.0, 7), n, std::to_string(n) + (n == 1 ? " client" : " clients"));
    }
    for (const double r : a.rates) {
        char label[32];
        std::snprintf(label, sizeof(label), "%.2f/s", r);
        run(sched, make(a.requests ? a.requests : 32, r, 11), 0, label);
    }
    sched.stop();
    return 0;
}

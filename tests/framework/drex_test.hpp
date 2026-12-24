// Minimal self-registering test framework shared by every DREX C++ test binary under tests/.
//
//   DREX_TEST(name, "tag1,tag2") { t.expect(cond, "message"); t.near(a, b, tol, "what"); t.skip("why"); }
//
// Binary options:  --filter <substr>   run tests whose name or tags contain <substr>
//                                      (several, separated by commas: any of them)
//                  --shard <k>/<n>     run the k-th of n parts (k from 0), for running one suite in parallel
//                  --list              list tests
//                  --json <path>       write machine-readable results (consumed by python/tests/run_all.py)
// Exit code: 0 when no test failed (skips are not failures), 1 otherwise.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#undef near // <windows.h> defines it, and Ctx has a member of this name

namespace drex_test {

struct SkipTest { std::string reason; };

class Ctx {
public:
    explicit Ctx(std::string name) : name_(std::move(name)) {}

    bool expect(bool cond, const std::string& msg) {
        ++checks_;
        if (!cond) {
            ++failures_;
            if (failures_ <= 25) std::cerr << "    FAIL: " << msg << "\n";
        }
        return cond;
    }
    bool near(double got, double want, double tol, const std::string& what) {
        const bool ok = std::isfinite(got) && std::fabs(got - want) <= tol;
        if (!ok) {
            std::ostringstream os;
            os << what << ": got " << got << " want " << want << " (tol " << tol << ")";
            return expect(false, os.str());
        }
        return expect(true, what);
    }
    [[noreturn]] void skip(const std::string& reason) { throw SkipTest{reason}; }
    void note(const std::string& s) { notes_.push_back(s); std::cout << "    " << s << "\n"; }

    int failures() const noexcept { return failures_; }
    int checks() const noexcept { return checks_; }
    const std::vector<std::string>& notes() const noexcept { return notes_; }

private:
    std::string name_;
    int failures_ = 0;
    int checks_ = 0;
    std::vector<std::string> notes_;
};

struct TestCase {
    std::string name;
    std::string tags;
    std::function<void(Ctx&)> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Reg {
    Reg(const char* name, const char* tags, std::function<void(Ctx&)> fn) {
        registry().push_back({name, tags, std::move(fn)});
    }
};

inline std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) o += ' ';
                else o += c;
        }
    }
    return o;
}

inline int run_all(int argc, char** argv, const char* suite) {
    std::vector<std::string> filters;      // a case runs when any of them is part of its name or tags
    std::string json_path;
    int shard = 0, shards = 1;             // --shard 0/2 and --shard 1/2 together run every case once
    bool list = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--filter" && i + 1 < argc) {
            std::stringstream names(argv[++i]);
            for (std::string f; std::getline(names, f, ',');) if (!f.empty()) filters.push_back(f);
        }
        else if (a == "--shard" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d/%d", &shard, &shards) != 2 || shards < 1 || shard < 0 || shard >= shards) {
                std::cerr << "--shard takes k/n with 0 <= k < n\n";
                return 2;
            }
        }
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--list") list = true;
        else {
            std::cerr << "unknown option " << a << "\nusage: [--list] [--filter name,tag,...] [--shard k/n] [--json file]\n";
            return 2;
        }
    }
    struct Result { std::string name, tags, status, detail; int checks; double ms; };
    std::vector<Result> results;
    int n_fail = 0, n_pass = 0, n_skip = 0;
    std::cout << "=== " << suite << " ===\n";
    int position = 0;
    for (auto& tc : registry()) {
        if (!filters.empty() && std::none_of(filters.begin(), filters.end(), [&](const std::string& f) {
                return tc.name.find(f) != std::string::npos || tc.tags.find(f) != std::string::npos;
            })) continue;
        if (position++ % shards != shard) continue;
        if (list) { std::cout << tc.name << "  [" << tc.tags << "]\n"; continue; }
        Ctx ctx(tc.name);
        std::string status = "pass", detail;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            tc.fn(ctx);
            if (ctx.failures() > 0) {
                status = "fail";
                detail = std::to_string(ctx.failures()) + " of " + std::to_string(ctx.checks()) + " checks failed";
            }
        } catch (const SkipTest& s) {
            status = "skip";
            detail = s.reason;
        } catch (const std::exception& e) {
            status = "fail";
            detail = std::string("exception: ") + e.what();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (const auto& n : ctx.notes()) {
            if (!detail.empty()) detail += "; ";
            detail += n;
        }
        const char* tag = status == "pass" ? "[PASS]" : (status == "skip" ? "[SKIP]" : "[FAIL]");
        std::cout << tag << " " << tc.name;
        if (status != "pass" && !detail.empty()) std::cout << "  -- " << detail.substr(0, 300);
        std::cout << "  (" << static_cast<int>(ms) << " ms)\n" << std::flush;
        (status == "pass" ? n_pass : status == "skip" ? n_skip : n_fail)++;
        results.push_back({tc.name, tc.tags, status, detail, ctx.checks(), ms});
    }
    if (list) return 0;
    std::cout << "--- " << suite << ": " << n_pass << " passed, " << n_fail << " failed, " << n_skip << " skipped ---\n";
    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\"suite\":\"" << json_escape(suite) << "\",\"tests\":[";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            f << (i ? "," : "") << "{\"name\":\"" << json_escape(r.name) << "\",\"tags\":\"" << json_escape(r.tags)
              << "\",\"status\":\"" << r.status << "\",\"detail\":\"" << json_escape(r.detail)
              << "\",\"checks\":" << r.checks << ",\"ms\":" << r.ms << "}";
        }
        f << "]}\n";
    }
    return n_fail ? 1 : 0;
}

// Directory holding generated fixtures (tests/fixtures/<area>: kernels, tokenizer, models), written by the
// generators in python/tests/fixtures and python/models. Overridable for on-device runs.
inline std::string fixture_dir(const char* area) {
    if (const char* env = std::getenv("DREX_TEST_FIXTURES")) return std::string(env) + "/" + area;
#ifdef DREX_TESTS_SOURCE_DIR
    return std::string(DREX_TESTS_SOURCE_DIR) + "/fixtures/" + area;
#else
    return std::string("tests/fixtures/") + area;
#endif
}

} // namespace drex_test

#define DREX_TEST_CAT2(a, b) a##b
#define DREX_TEST_CAT(a, b) DREX_TEST_CAT2(a, b)
#define DREX_TEST(name, tags)                                                                   \
    static void name(::drex_test::Ctx& t);                                                      \
    static ::drex_test::Reg DREX_TEST_CAT(drex_test_reg_, name)(#name, tags, &name);            \
    static void name([[maybe_unused]] ::drex_test::Ctx& t)

#define DREX_TEST_MAIN(suite) \
    int main(int argc, char** argv) { return ::drex_test::run_all(argc, argv, suite); }

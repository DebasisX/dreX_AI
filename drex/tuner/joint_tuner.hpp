#pragma once

#include "drex/profiler/hw_profile.hpp"
#include "drex/tuner/promotion.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace drex::strategy {

// ============================================================================
// Joint kernel-parameter search by successive elimination.
//
// Candidates are complete policies, so interacting parameters (rows per kernel, unroll,
// prefetch, threads) are judged together instead of one after another. Timing is injected:
// the search itself touches no clock and no hardware.
// ============================================================================
struct KernelCandidate {
    CpuDtypeKernelPolicy policy;
    std::string          label;
    bool                 pinned = false; // never eliminated before the final comparison
};

struct JointSearchOptions {
    std::size_t keep_divisor   = 2;    // survivors per round = ceil(n / keep_divisor)
    std::size_t finalists      = 2;    // unpinned candidates that reach the final
    std::size_t final_pairs    = 5;    // paired samples against the incumbent
    double      min_gain       = 0.03; // the winner's median paired time reduction
    double      min_win_ratio  = 0.8;  // share of pairs in which the winner was faster
};

struct JointSearchResult {
    std::size_t winner     = 0;       // index into the candidate list (0 = incumbent)
    double      gain       = 0.0;     // median paired time reduction against the incumbent
    std::size_t trials     = 0;
    bool        completed  = false;   // false: budget ran out, so the incumbent was kept
    std::vector<double> median_s;     // per candidate (0 = never measured)
};

// cands[0] is the incumbent. `measure(i)` returns seconds for one sample (<= 0 or NaN = failed).
// `remaining_s()` is the time left until the shared deadline; a trial starts only if the slowest
// sample seen so far still fits.
template <typename Measure, typename Remaining>
JointSearchResult joint_search(const std::vector<KernelCandidate>& cands, Measure&& measure,
                               Remaining&& remaining_s, const JointSearchOptions& opt = {}) {
    JointSearchResult r;
    r.median_s.assign(cands.size(), 0.0);
    if (cands.empty()) return r;

    std::vector<std::vector<double>> samples(cands.size());
    std::vector<bool> failed(cands.size(), false);
    double slowest = 0.0;
    const auto sample = [&](std::size_t i, double& out) {
        if (remaining_s() <= slowest) return false;
        out = measure(i);
        ++r.trials;
        if (!std::isfinite(out) || out <= 0.0) { failed[i] = true; out = 0.0; return true; }
        slowest = std::max(slowest, out);
        samples[i].push_back(out);
        return true;
    };
    const auto finish = [&] {
        for (std::size_t i = 0; i < cands.size(); ++i) r.median_s[i] = median_of(samples[i]);
        return r;
    };

    std::vector<std::size_t> alive(cands.size());
    for (std::size_t i = 0; i < alive.size(); ++i) alive[i] = i;
    const auto free_count = [&] {
        return static_cast<std::size_t>(std::count_if(alive.begin(), alive.end(), [&](std::size_t i) {
            return i != 0 && !cands[i].pinned;
        }));
    };

    // Elimination rounds. The order is reversed every round so drift does not favour one end.
    for (std::size_t round = 0; free_count() > opt.finalists; ++round) {
        for (std::size_t j = 0; j < alive.size(); ++j) {
            const std::size_t i = alive[round % 2 ? alive.size() - 1 - j : j];
            double s = 0.0;
            if (!failed[i] && !sample(i, s)) return finish();
        }
        if (failed[0]) return finish();
        std::vector<std::size_t> ranked;
        for (const std::size_t i : alive)
            if (i != 0 && !cands[i].pinned && !failed[i]) ranked.push_back(i);
        std::stable_sort(ranked.begin(), ranked.end(), [&](std::size_t a, std::size_t b) {
            return median_of(samples[a]) < median_of(samples[b]);
        });
        const std::size_t divisor = std::max<std::size_t>(2, opt.keep_divisor);
        const std::size_t keep = std::max(opt.finalists, (ranked.size() + divisor - 1) / divisor);
        if (ranked.size() > keep) ranked.resize(keep);
        std::vector<std::size_t> next;
        for (const std::size_t i : alive)
            if (i == 0 || (cands[i].pinned && !failed[i]) || std::find(ranked.begin(), ranked.end(), i) != ranked.end())
                next.push_back(i);
        alive = std::move(next);
    }

    // Final: fresh paired samples, so the noise that helped a candidate survive is not reused
    const std::size_t pairs = std::max<std::size_t>(3, opt.final_pairs);
    std::vector<std::vector<double>> gains(cands.size());
    for (std::size_t p = 0; p < pairs; ++p) {
        std::vector<double> t(cands.size(), 0.0);
        for (std::size_t j = 0; j < alive.size(); ++j) {
            const std::size_t i = alive[p % 2 ? alive.size() - 1 - j : j];
            if (!failed[i] && !sample(i, t[i])) return finish();
        }
        if (failed[0]) return finish();
        for (const std::size_t i : alive)
            if (i != 0 && !failed[i]) gains[i].push_back(1.0 - t[i] / t[0]);
    }
    r.completed = true;
    for (const std::size_t i : alive) {
        if (i == 0 || failed[i]) continue;
        const double g = median_of(gains[i]);
        const auto wins = std::count_if(gains[i].begin(), gains[i].end(), [](double x) { return x > 0.0; });
        if (g >= opt.min_gain && g > r.gain &&
            static_cast<double>(wins) >= opt.min_win_ratio * static_cast<double>(gains[i].size())) {
            r.gain = g;
            r.winner = i;
        }
    }
    return finish();
}

// ----------------------------------------------------------------------------
// F16 GEMV candidates for one operator shape
// ----------------------------------------------------------------------------
struct GemvSearchSpace {
    std::vector<std::size_t>  nr        = {1, 2, 4, 8};
    std::vector<std::size_t>  unroll    = {4, 8};
    std::vector<PrefetchHint> hints     = {PrefetchHint::T0, PrefetchHint::NTA};
    std::vector<std::size_t>  distances = {256, 512};
    std::vector<std::size_t>  threads   = {0};          // 0 = planner decides
    bool                      direct_bf16 = true;       // also try BF16 activations without widening
};

// A policy that applies the same GEMV kernel whichever stride class the shape falls into.
// It is installed for one exact shape, so the other class is never reached through it.
inline CpuDtypeKernelPolicy with_gemv(CpuDtypeKernelPolicy p, std::size_t nr, std::size_t unroll, PrefetchHint hint,
                                      std::size_t distance, std::size_t threads, bool direct) noexcept {
    p.tuned = true;
    p.gemv_nr = p.gemv_nr_aliased = nr;
    p.gemv_k_unroll = p.gemv_k_unroll_aliased = unroll;
    p.gemv_prefetch_hint = p.gemv_prefetch_hint_aliased = hint;
    p.gemv_prefetch_bytes = p.gemv_prefetch_bytes_aliased = hint == PrefetchHint::None ? 0 : distance;
    p.gemv_threads = threads;
    p.direct_bf16_act = direct;
    return p;
}

// [0] = incumbent, then the streaming baseline (one row, unroll 8, hardware prefetch only), which
// always reaches the final, then the full cross product without duplicates.
inline std::vector<KernelCandidate> gemv_candidates(const CpuDtypeKernelPolicy& incumbent, const GemvSearchSpace& space = {}) {
    std::vector<KernelCandidate> out;
    out.push_back({incumbent, "incumbent", true});
    const auto push = [&](const CpuDtypeKernelPolicy& p, std::string label, bool pinned) {
        for (const KernelCandidate& c : out)
            if (c.policy == p) return;
        out.push_back({p, std::move(label), pinned});
    };
    push(with_gemv(incumbent, 1, 8, PrefetchHint::None, 0, 0, false), "nr1-u8-none-t0", true);
    for (const std::size_t t : space.threads)
        for (const std::size_t nr : space.nr)
            for (const std::size_t u : space.unroll)
                for (const bool direct : {false, true}) {
                    if (direct && !space.direct_bf16) continue;
                    const std::string base = "nr" + std::to_string(nr) + "-u" + std::to_string(u);
                    const std::string tail = "-t" + std::to_string(t) + (direct ? "-bf16" : "");
                    push(with_gemv(incumbent, nr, u, PrefetchHint::None, 0, t, direct), base + "-none" + tail, false);
                    for (const PrefetchHint h : space.hints)
                        for (const std::size_t d : space.distances) {
                            if (h == PrefetchHint::None || d == 0) continue;
                            push(with_gemv(incumbent, nr, u, h, d, t, direct),
                                 base + "-" + prefetch_hint_name(h) + std::to_string(d) + tail, false);
                        }
                }
    return out;
}

} // namespace drex::strategy

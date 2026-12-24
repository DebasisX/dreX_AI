#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace drex {

// ============================================================================
// Speculative decoding: guess the next tokens, check them in one pass over the weights, keep those the model would have
// chosen itself. The output is the same with and without it; only the speed differs.
//
// How many guesses to check is decided for every step from two things measured while running: what a step with n rows
// costs (StepCost) and how often guesses of this kind were right (HitRate). No guess is checked when none pays off.
// ============================================================================

// Most guesses for one sequence: from 16 rows of a sequence on, attention runs as matrix products (tile::kMinQueries), with other last bits
inline constexpr std::size_t kMaxGuesses = 14;

// Seconds of a step by its number of rows (running sequences plus guesses)
class StepCost {
public:
    static constexpr std::size_t kMaxRows = 31; // from 32 rows on, other kernels run and the last bits can differ

    void observe(std::size_t rows, double sec) noexcept {
        if (rows == 0 || rows > kMaxRows || sec <= 0.0) return;
        ++step_;
        Entry& e = at_[rows];
        e.sec = fresh(rows) ? e.sec + 0.25 * (std::min(sec, 2.0 * e.sec) - e.sec) : sec;
        e.step = step_;
    }
    // Measured, or derived from the nearest measured row counts. Only ratios mean something before the first measurement.
    double estimate(std::size_t rows) const noexcept {
        std::size_t lo = rows, hi = rows;
        while (lo > 0 && !fresh(lo)) --lo;
        while (hi <= kMaxRows && !fresh(hi)) ++hi;
        if (lo == rows) return at_[rows].sec;
        if (lo == 0) return hi > kMaxRows ? prior(rows) : at_[hi].sec * prior(rows) / prior(hi);
        const double below = at_[lo].sec, steps = static_cast<double>(rows - lo);
        if (hi <= kMaxRows) return below + (at_[hi].sec - below) * steps / static_cast<double>(hi - lo);
        std::size_t lower = lo - 1;
        while (lower > 0 && !fresh(lower)) --lower;
        double slope = below * kRowCost / prior(lo);
        if (lower > 0) slope = std::max(slope, (below - at_[lower].sec) / static_cast<double>(lo - lower));
        return below + slope * steps;
    }

private:
    static constexpr double kRowCost = 0.08;        // assumed until measured: low, so that the first guesses are tried
    static constexpr std::uint64_t kForget = 512;   // steps after which a row count is measured again
    struct Entry { double sec = 0.0; std::uint64_t step = 0; };
    static double prior(std::size_t rows) noexcept { return 1.0 + kRowCost * static_cast<double>(rows - 1); }
    bool fresh(std::size_t rows) const noexcept { return at_[rows].step != 0 && step_ - at_[rows].step < kForget; }
    std::array<Entry, kMaxRows + 1> at_{};
    std::uint64_t step_ = 0;
};

// Share of right guesses, starting from an expectation that counts as much as kWeight guesses
struct HitRate {
    static constexpr double kWeight = 8.0;
    double hits = 0.0, tries = 0.0;
    double rate(double expected) const noexcept { return (hits + kWeight * expected) / (tries + kWeight); }
    void add(bool hit) noexcept { hits += hit ? 1.0 : 0.0; tries += 1.0; }
};

struct Guess {
    std::size_t token = 0;
    double      right = 0.0; // probability that this guess and all before it are right
    std::uint32_t kind = 0;  // whose HitRate it counts for
};

// How many of the guesses to check, best first, next to `sequences` rows that run anyway: the number with the most expected
// tokens per second. `right` must not increase.
inline std::size_t guesses_worth_checking(const StepCost& cost, std::size_t sequences, std::span<const double> right) noexcept {
    double tokens = static_cast<double>(sequences), best = 1.02 * tokens / cost.estimate(sequences); // 2%: not worth it for less
    std::size_t count = 0;
    for (std::size_t n = 0; n < right.size() && sequences + n + 1 <= StepCost::kMaxRows; ++n) {
        tokens += right[n];
        if (const double speed = tokens / cost.estimate(sequences + n + 1); speed > best) { best = speed; count = n + 1; }
    }
    return count;
}

// Guesses what followed the longest earlier match of the last tokens, in the prompt or in the output so far
class LookupDrafter {
public:
    void start(std::span<const std::size_t> tokens) {
        history_.clear();
        previous_.clear();
        last_.clear();
        rates_ = {};
        history_.reserve(tokens.size() + 256);
        previous_.reserve(tokens.size() + 256);
        for (const std::size_t t : tokens) push(t);
    }
    void push(std::size_t token) {
        const auto at = static_cast<std::uint32_t>(history_.size());
        const auto [it, first] = last_.try_emplace(token, at);
        previous_.push_back(first ? kNone : it->second);
        it->second = at;
        history_.push_back(token);
    }
    // At most `most` guesses; ends where being right gets unlikely
    void propose(std::size_t most, std::vector<Guess>& out) const {
        out.clear();
        if (history_.empty()) return;
        const std::size_t end = history_.size() - 1;
        std::size_t length = 0, from = 0;
        bool agree = true; // all matches of this length continue the same way
        std::uint32_t at = previous_[end];
        for (std::size_t seen = 0; at != kNone && seen < kCandidates; ++seen, at = previous_[at]) {
            std::size_t n = 1;
            while (n < kLongest && n <= at && history_[at - n] == history_[end - n]) ++n;
            if (n > length) { length = n; from = at + 1; agree = true; }
            else if (n == length && history_[at + 1] != history_[from]) agree = false;
        }
        if (length == 0) return;
        double right = 1.0;
        for (std::size_t j = 0; j < most; ++j) {
            const std::uint32_t kind = kind_of(length + j, agree || j > 0);
            right *= rates_[kind].rate(kExpected[kind]);
            if (right < 0.05) break;
            // A match that reaches the end goes on with the guesses themselves: a repeating passage
            out.push_back({from + j <= end ? history_[from + j] : out[from + j - end - 1].token, right, kind});
        }
    }
    // The first `right` of the checked guesses were right
    void judged(std::span<const Guess> checked, std::size_t right) noexcept {
        for (std::size_t j = 0; j < checked.size() && j <= right; ++j) rates_[checked[j].kind].add(j < right);
    }

private:
    static constexpr std::uint32_t kNone = 0xFFFFFFFFu;
    static constexpr std::size_t kCandidates = 64, kLongest = 16;
    // By length of the match (1, 2, 3, 4, 5-7, 8-15, 16+); first row: earlier matches disagree about the next token.
    // Starting points, from answers of three small models to eight kinds of request; each request then counts its own.
    static constexpr std::array<double, 14> kExpected{0.11, 0.19, 0.20, 0.30, 0.30, 0.40, 0.60, 0.40, 0.57, 0.61, 0.71, 0.76, 0.86, 0.98};
    static std::uint32_t kind_of(std::size_t length, bool agree) noexcept {
        const std::uint32_t l = length < 5 ? static_cast<std::uint32_t>(length) - 1 : length < 8 ? 4u : length < 16 ? 5u : 6u;
        return l + (agree ? 7u : 0u);
    }
    std::vector<std::size_t>   history_;
    std::vector<std::uint32_t> previous_; // the same token's position before this one
    std::unordered_map<std::size_t, std::uint32_t> last_;
    std::array<HitRate, 14>    rates_{};
};

} // namespace drex
